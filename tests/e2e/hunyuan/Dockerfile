ARG OMNI_IMAGE
FROM ${OMNI_IMAGE}

# Reuse verified bytes across changes to the rolling Omni parent.
RUN --mount=type=bind,source=hunyuan_inputs.py,target=/tmp/hunyuan_inputs.py \
    --mount=type=cache,id=inferrsi-hunyuan-inputs,target=/var/cache/hunyuan-inputs,sharing=locked \
    python3 /tmp/hunyuan_inputs.py
