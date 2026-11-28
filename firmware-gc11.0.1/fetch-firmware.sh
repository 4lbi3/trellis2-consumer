#!/usr/bin/env bash
# Downloads the amdgpu GC 11.0.1 firmware (Radeon 780M/760M, Phoenix/Hawk Point) from the
# linux-firmware commit in SOURCE.txt and verifies it against SHA256SUMS.
# The binaries are not stored in this repository (AMD firmware license: get them from linux-firmware).
# Then: sudo bash install-fix.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
commit=$(awk '{print $3}' SOURCE.txt)
mkdir -p amdgpu
while read -r f; do
  [ -f "amdgpu/$f" ] || curl -sSfL --max-time 120 -o "amdgpu/$f" \
    "https://gitlab.com/kernel-firmware/linux-firmware/-/raw/$commit/amdgpu/$f"
done < files.txt
(cd amdgpu && sha256sum -c ../SHA256SUMS)
echo "Firmware ready in $(pwd)/amdgpu. Install with: sudo bash install-fix.sh"
