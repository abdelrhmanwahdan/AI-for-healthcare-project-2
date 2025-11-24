#!/bin/bash

# LOCAL MODE — no Orthanc
echo "Running local DICOM listener on port 106..."

# Create routed folder if not exists
ROUTED_DIR="/datadrive/routed"
sudo mkdir -p $ROUTED_DIR
sudo chmod 777 $ROUTED_DIR

# Start DCMTK listener
sudo storescp 106 -v -aet HIPPOAI -od $ROUTED_DIR --sort-on-study-uid st

