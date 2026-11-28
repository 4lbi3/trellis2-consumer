#!/usr/bin/env bash
# Workaround for MES-related GPU resets on Radeon 780M / 760M (gfx1103, GC 11.0.1) under ROCm.
#  1. Installs upstream linux-firmware GC 11.0.1 files into /lib/firmware/updates
#     (they take precedence over the distribution package, which is left untouched).
#  2. Adds the kernel parameter amdgpu.cwsr_enable=0 through a GRUB drop-in.
#  3. Regenerates the initramfs and the GRUB configuration.
# The reboot is NOT automatic: do it when convenient.
#
# Usage:    ./fetch-firmware.sh && sudo bash install-fix.sh
# Rollback: sudo bash install-fix.sh --rollback
set -euo pipefail
cd "$(dirname "$0")"

[ "$(id -u)" -eq 0 ] || { echo "Run with sudo"; exit 1; }

FW_DST=/lib/firmware/updates/amdgpu
GRUB_DROPIN=/etc/default/grub.d/99-amdgpu-cwsr.cfg

if [ "${1:-}" = "--rollback" ]; then
    while read -r f; do rm -fv "$FW_DST/$f"; done < files.txt
    rm -fv "$GRUB_DROPIN"
    update-initramfs -u -k "$(uname -r)"
    update-grub
    echo "Rollback done: reboot to return to the distribution firmware and the default cwsr setting."
    exit 0
fi

[ -d amdgpu ] || { echo "Firmware files missing: run ./fetch-firmware.sh first"; exit 1; }
(cd amdgpu && sha256sum -c ../SHA256SUMS)

install -d -m 0755 "$FW_DST"
while read -r f; do install -m 0644 "amdgpu/$f" "$FW_DST/$f"; done < files.txt
echo "Firmware installed in $FW_DST:"; ls -l "$FW_DST"

install -d -m 0755 /etc/default/grub.d
cat > "$GRUB_DROPIN" <<'EOF'
# Workaround for MES resets on Radeon 780M with ROCm (see ROCm/TheRock#9253)
GRUB_CMDLINE_LINUX_DEFAULT="$GRUB_CMDLINE_LINUX_DEFAULT amdgpu.cwsr_enable=0"
EOF
echo "Created $GRUB_DROPIN"

update-initramfs -u -k "$(uname -r)"
lsinitramfs "/boot/initrd.img-$(uname -r)" | grep -E 'firmware/updates/amdgpu/gc_11_0_1' \
  || echo "NOTE: the updated files are not in the initramfs (amdgpu loads them from disk if the module is not in the initramfs)"
update-grub

echo
echo "Done. Reboot with: sudo reboot"
echo "After the reboot, check:"
echo "  cat /sys/module/amdgpu/parameters/cwsr_enable                # expect 0"
echo "  cat /sys/class/drm/card0/device/fw_version/mes_fw_version    # 0x00000096 or newer"
