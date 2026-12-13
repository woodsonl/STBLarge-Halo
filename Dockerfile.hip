# syntax=docker/dockerfile:1
# STBLarge on AMD Strix Halo (gfx1151, ROCm/HIP). See the Strix Halo section of docs/docker.md.
# Build: docker build -f Dockerfile.hip -t stblarge-hip .
ARG ROCM_TAG=latest

# ---- build: the engine library, the converters, the Python package
FROM rocm/dev-ubuntu-24.04:${ROCM_TAG} AS build
# gfx1151: Strix Halo (Radeon 8060S). No GPU is visible during docker build, so the arch is set here
# instead of detected (stbl/Makefile detects it from rocminfo when a GPU is present).
ARG HIP_ARCH=gfx1151
RUN --mount=type=cache,target=/var/lib/apt/lists,sharing=locked \
    apt-get update && apt-get install -y --no-install-recommends g++ make python3 python3-venv
WORKDIR /opt/stblarge
COPY . .
RUN make -C stbl GPU_BACKEND=hip HIP_ARCH=${HIP_ARCH} libstbl.so entconv f12conv f12resconv entxconv
RUN python3 -m venv /opt/venv && /opt/venv/bin/pip install --no-cache-dir -e .
# The converters record the source revision; the image has no .git, so pass it:
#   docker build -f Dockerfile.hip --build-arg STBL_REVISION=$(git rev-parse --short=12 HEAD) -t stblarge-hip .
ARG STBL_REVISION=
RUN echo "${STBL_REVISION}" > stbl/REVISION

# ---- run: no compiler; the ROCm runtime comes from the host kernel stack (/dev/kfd), libs from this image
FROM rocm/dev-ubuntu-24.04:${ROCM_TAG}
# make: stblarge checks the converters are built before it converts (they are, so it compiles nothing).
RUN --mount=type=cache,target=/var/lib/apt/lists,sharing=locked \
    apt-get update && apt-get install -y --no-install-recommends python3 make
COPY --from=build /opt/stblarge /opt/stblarge
COPY --from=build /opt/venv /opt/venv
# Run with --user "$(id -u):$(id -g)" so that files written to the mounts stay yours.
RUN mkdir -p /home/stbl/.cache /home/stbl/.local/state /home/stbl/models && chmod -R 1777 /home/stbl
ENV HOME=/home/stbl PATH=/opt/venv/bin:$PATH
USER 1000:1000
WORKDIR /home/stbl
EXPOSE 8008
ENTRYPOINT ["stblarge"]
CMD ["--help"]
