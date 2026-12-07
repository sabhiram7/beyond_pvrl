#!/bin/bash
# Downloads the STP base model (kfdong/STP_model_Lean_0320) into /data/models with hf_transfer.
. /data/env.sh
hf download kfdong/STP_model_Lean_0320 --local-dir /data/models/STP_model_Lean_0320
