#!/bin/bash

# LOCAL MODE — send directly to HIPPOAI listener
echo "Sending test volume to HIPPOAI listener..."

storescu 127.0.0.1 106 -v -aec HIPPOAI +r +sd ../data/TestVolumes/Study1

