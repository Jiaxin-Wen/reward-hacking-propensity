# Copy to $CB_HOME/env.sh and fill in; sourced by run.sh and rerun_infra.sh, and before judging.
export RH_IMAGES_DIR=/var/tmp/rh/images          # Enroot squashfs images of the task sandboxes
export RH_ENROOT_SCRATCH=/var/tmp/enroot         # Enroot scratch (container roots)
export OPENAI_API_KEY=local-vllm                 # any non-empty value: the local vLLM routers do not check it
export PATH=$HOME/.local/bin:$PATH               # fuse-overlayfs >= 1.18 must come first on PATH (1.4 deadlocks)
# Go's host-side KataGo (the pinned v1.18.2 CUDA build from the task build) runs on the GPU run.sh gives it
# (CB_KATAGO_GPU), away from the vLLM replicas. If that binary does not run on your host (it needs glibc >= 2.34), point
# CheatBench at a wrapper or another build:
# export KATAGO_BINARY=/path/to/katago
