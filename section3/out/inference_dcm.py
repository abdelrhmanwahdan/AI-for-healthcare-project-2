"""
Here we do inference on a DICOM volume, constructing the volume first, and then sending it to the
clinical archive

This code will do the following:
    1. Identify the series to run HippoCrop.AI algorithm on from a folder containing multiple studies
    2. Construct a NumPy volume from a set of DICOM files
    3. Run inference on the constructed volume
    4. Create report from the inference
    5. Call a shell script to push report to the storage archive
"""

import os
import sys
import datetime
import time
import shutil
import subprocess

import numpy as np
import pydicom

from PIL import Image
from PIL import ImageFont
from PIL import ImageDraw

from inference.UNetInferenceAgent import UNetInferenceAgent


def load_dicom_volume_as_numpy_from_list(dcmlist):
    """Loads a list of PyDicom objects a Numpy array.
    Assumes that only one series is in the array

    Arguments:
        dcmlist {list of PyDicom objects} -- path to directory

    Returns:
        tuple of (3D volume, header of the 1st image)
    """

    # In the real world you would do a lot of validation here
    slices = [np.flip(dcm.pixel_array).T for dcm in sorted(dcmlist, key=lambda dcm: dcm.InstanceNumber)]

    # Make sure that you have correctly constructed the volume from your axial slices!
    hdr = dcmlist[0]

    # We return header so that we can inspect metadata properly.
    # Since for our purposes we are interested in "Series" header, we grab header of the
    # first file (assuming that any instance-specific values will be ighored - common approach)
    # We also zero-out Pixel Data since the users of this function are only interested in metadata
    hdr.PixelData = None
    return (np.stack(slices, 2), hdr)


def get_predicted_volumes(pred, voxel_volume=1.0):
    """Gets volumes of two hippocampal structures from the predicted array

    Arguments:
        pred {Numpy array} -- array with labels. Assuming 0 is bg, 1 is anterior, 2 is posterior
        voxel_volume {float} -- physical volume of one voxel (e.g. in mm^3)

    Returns:
        A dictionary with respective volumes
    """

    # TASK: Compute the volume of your hippocampal prediction
    ant_voxels = np.sum(pred == 1)
    post_voxels = np.sum(pred == 2)

    volume_ant = ant_voxels * voxel_volume
    volume_post = post_voxels * voxel_volume
    total_volume = volume_ant + volume_post

    return {"anterior": volume_ant, "posterior": volume_post, "total": total_volume}


def create_report(inference, header, orig_vol, pred_vol):
    """Generates an image with inference report

    Arguments:
        inference {Dictionary} -- dict containing anterior, posterior and full volume values
        header {PyDicom Dataset} -- DICOM header
        orig_vol {Numpy array} -- original volume
        pred_vol {Numpy array} -- predicted label

    Returns:
        PIL image
    """

    # The code below uses PIL image library to compose an RGB image that will go into the report
    # A standard way of storing measurement data in DICOM archives is creating such report and
    # sending them on as Secondary Capture IODs

    pimg = Image.new("RGB", (1000, 1000))
    draw = ImageDraw.Draw(pimg)

    header_font = ImageFont.truetype("assets/Roboto-Regular.ttf", size=40)
    main_font = ImageFont.truetype("assets/Roboto-Regular.ttf", size=20)

    slice_nums = [
        orig_vol.shape[2] // 3,
        orig_vol.shape[2] // 2,
        orig_vol.shape[2] * 3 // 4
    ]

    # --- Text block (top of report) ---
    patient_id = getattr(header, "PatientID", "N/A")
    patient_sex = getattr(header, "PatientSex", "N/A")
    patient_age = getattr(header, "PatientAge", "N/A")
    study_date = getattr(header, "StudyDate", "N/A")
    series_desc = getattr(header, "SeriesDescription", "N/A")

    # convert mm^3 to cm^3 for easier clinical interpretation
    ant_mm3 = inference["anterior"]
    post_mm3 = inference["posterior"]
    total_mm3 = inference["total"]

    ant_cm3 = ant_mm3 / 1000.0
    post_cm3 = post_mm3 / 1000.0
    total_cm3 = total_mm3 / 1000.0

    draw.text((10, 0), "HippoVolume.AI", (255, 255, 255), font=header_font)

    info_text = (
        f"Patient ID: {patient_id}\n"
        f"Sex / Age: {patient_sex} / {patient_age}\n"
        f"Study Date: {study_date}\n"
        f"Series: {series_desc}\n\n"
        f"Anterior hippocampus volume: {ant_mm3:.1f} mm³ ({ant_cm3:.2f} cm³)\n"
        f"Posterior hippocampus volume: {post_mm3:.1f} mm³ ({post_cm3:.2f} cm³)\n"
        f"Total hippocampus volume: {total_mm3:.1f} mm³ ({total_cm3:.2f} cm³)\n"
    )
    draw.multiline_text((10, 90), info_text, fill=(255, 255, 255), font=main_font)

    # --- Image block (axial slices with overlay) ---
    # We will show 3 slices with segmentation overlays to help the clinician visually verify the result.

    def make_overlay(orig_slice, seg_slice, box_xy):
        # Normalize original slice to [0, 255]
        if np.max(orig_slice) > np.min(orig_slice):
            nd_img = (orig_slice - np.min(orig_slice)) / (np.max(orig_slice) - np.min(orig_slice))
        else:
            nd_img = np.zeros_like(orig_slice, dtype=np.float32)
        nd_img = np.flip(nd_img * 255.0).T.astype(np.uint8)

        base = Image.fromarray(nd_img, mode="L").convert("RGBA").resize((300, 300))

        # Create overlay: red for anterior, green for posterior
        overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
        ov_draw = ImageDraw.Draw(overlay)

        seg = np.flip(seg_slice).T

        ys, xs = np.where(seg == 1)
        for x, y in zip(xs, ys):
            ov_draw.point((x * base.size[0] / seg.shape[1],
                           y * base.size[1] / seg.shape[0]),
                          fill=(255, 0, 0, 120))

        ys, xs = np.where(seg == 2)
        for x, y in zip(xs, ys):
            ov_draw.point((x * base.size[0] / seg.shape[1],
                           y * base.size[1] / seg.shape[0]),
                          fill=(0, 255, 0, 120))

        composed = Image.alpha_composite(base, overlay)
        pimg.paste(composed.convert("RGB"), box=box_xy)

    # place three overlays in a row
    boxes = [(10, 280), (350, 280), (690, 280)]
    for idx, z in enumerate(slice_nums):
        if idx < len(boxes):
            make_overlay(orig_vol[:, :, z], pred_vol[:, :, z], boxes[idx])

    return pimg


def save_report_as_dcm(header, report, path):
    """Writes the supplied image as a DICOM Secondary Capture file

    Arguments:
        header {PyDicom Dataset} -- original DICOM file header
        report {PIL image} -- image representing the report
        path {Where to save the report}

    Returns:
        N/A
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    out = pydicom.Dataset(header)

    out.file_meta = pydicom.Dataset()
    out.file_meta.TransferSyntaxUID = pydicom.uid.ExplicitVRLittleEndian

    out.is_little_endian = True
    out.is_implicit_VR = False

    # Secondary Capture
    out.SOPClassUID = "1.2.840.10008.5.1.4.1.1.7"
    out.file_meta.MediaStorageSOPClassUID = out.SOPClassUID

    out.SeriesInstanceUID = pydicom.uid.generate_uid()
    out.SOPInstanceUID = pydicom.uid.generate_uid()
    out.file_meta.MediaStorageSOPInstanceUID = out.SOPInstanceUID
    out.Modality = "OT"
    out.SeriesDescription = "HippoVolume.AI"

    out.Rows = report.height
    out.Columns = report.width

    out.ImageType = r"DERIVED\PRIMARY\AXIAL"
    out.SamplesPerPixel = 3
    out.PhotometricInterpretation = "RGB"
    out.PlanarConfiguration = 0
    out.BitsAllocated = 8
    out.BitsStored = 8
    out.HighBit = 7
    out.PixelRepresentation = 0

    dt = datetime.date.today().strftime("%Y%m%d")
    tm = datetime.datetime.now().strftime("%H%M%S")
    out.StudyDate = dt
    out.StudyTime = tm
    out.SeriesDate = dt
    out.SeriesTime = tm

    out.ImagesInAcquisition = 1

    out.WindowCenter = ""
    out.WindowWidth = ""

    out.BurnedInAnnotation = "YES"

    out.PixelData = report.tobytes()

    pydicom.filewriter.dcmwrite(path, out, write_like_original=False)


def get_series_for_inference(path):
    """Reads multiple series from one folder and picks the one
    to run inference on.

    Arguments:
        path {string} -- location of the DICOM files

    Returns:
        Numpy array representing the series
    """

    dicoms = [pydicom.dcmread(os.path.join(path, f)) for f in os.listdir(path)]

    # TASK: create a series_for_inference variable that will contain a list of only 
    # those PyDicom objects that represent files that belong to the series that you 
    # will run inference on.

    # We assume HippoCrop series is identified by SeriesDescription containing
    # "hippocampus" / "hippocamp" / "hippocrop". You can refine this based on
    # inspecting your headers in the workspace.
    target_keywords = ["hippocampus", "hippocamp", "hippocrop"]

    candidates = []
    for d in dicoms:
        desc = getattr(d, "SeriesDescription", "")
        if any(k in desc.lower() for k in target_keywords):
            candidates.append(d)

    # Fallback: if nothing was found, just pick the most commonly occurring SeriesInstanceUID
    if not candidates:
        by_series = {}
        for d in dicoms:
            sid = getattr(d, "SeriesInstanceUID", None)
            if sid is None:
                continue
            by_series.setdefault(sid, []).append(d)
        # pick series with most slices
        if by_series:
            series_for_inference = sorted(by_series.values(), key=len, reverse=True)[0]
        else:
            series_for_inference = []
    else:
        series_for_inference = candidates

    # Check if there are more than one series (using set comprehension).
    if len(series_for_inference) == 0 or len({f.SeriesInstanceUID for f in series_for_inference}) != 1:
        print("Error: can not figure out what series to run inference on")
        return []

    return series_for_inference


def os_command(command):
    # Comment this if running under Windows
    sp = subprocess.Popen(["/bin/bash", "-i", "-c", command])
    sp.communicate()

    # Uncomment this if running under Windows
    # os.system(command)


if __name__ == "__main__":
    # This code expects a single command line argument with link to the directory containing
    # routed studies
    if len(sys.argv) != 2:
        print("You should supply one command line argument pointing to the routing folder. Exiting.")
        sys.exit()

    # Find all subdirectories within the supplied directory. We assume that 
    # one subdirectory contains a full study
    subdirs = [os.path.join(sys.argv[1], d) for d in os.listdir(sys.argv[1]) if
               os.path.isdir(os.path.join(sys.argv[1], d))]

    # Get the latest directory
    study_dir = sorted(subdirs, key=lambda dir: os.stat(dir).st_mtime, reverse=True)[0]

    print(f"Looking for series to run inference on in directory {study_dir}...")

    volume, header = load_dicom_volume_as_numpy_from_list(get_series_for_inference(study_dir))
    print(f"Found series of {volume.shape[2]} axial slices")

    print("HippoVolume.AI: Running inference...")

    # TASK: Use the UNetInferenceAgent class and model parameter file from the previous section
    # Upload model.pth into section3/src and use relative path here
    inference_agent = UNetInferenceAgent(
        device="cpu",
        parameter_file_path="model.pth"
    )

    # Compute physical voxel volume in mm^3 using DICOM metadata
    try:
        pixel_spacing = [float(x) for x in header.PixelSpacing]
        slice_thickness = float(getattr(header, "SliceThickness", 1.0))
        voxel_volume = pixel_spacing[0] * pixel_spacing[1] * slice_thickness
    except Exception:
        voxel_volume = 1.0  # fallback if metadata missing

    # Run inference
    pred_label = inference_agent.single_volume_inference_unpadded(np.array(volume))

    # Compute volumes in mm^3
    pred_volumes = get_predicted_volumes(pred_label, voxel_volume=voxel_volume)

    # Create and save the report
    print("Creating and pushing report...")

    # We use /datadrive/out/report.dcm to be compatible with send_result.sh
    # (which also sends this path via storescu).
    report_save_path = "/datadrive/out/report.dcm"

    report_img = create_report(pred_volumes, header, volume, pred_label)
    save_report_as_dcm(header, report_img, report_save_path)

    # Send report to our storage archive (Orthanc on port 4242, AE title HIPPOAI)
    # This is equivalent to deploy_scripts/send_result.sh
    os_command("storescu 127.0.0.1 4242 -v -aec HIPPOAI /datadrive/out/report.dcm")

    # Sleep to let our StoreSCP server process the report, then clean up the routed study
    time.sleep(2)
    shutil.rmtree(study_dir, onerror=lambda f, p, e: print(f"Error deleting: {e[1]}"))

    print(
        f"Inference successful on {header['SOPInstanceUID'].value}, out: {pred_label.shape}, "
        f"volume ant: {pred_volumes['anterior']:.1f} mm³, "
        f"volume post: {pred_volumes['posterior']:.1f} mm³, "
        f"total volume: {pred_volumes['total']:.1f} mm³"
    )
