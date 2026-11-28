# Radeon 780M / 760M (gfx1103): fixing GPU resets under ROCm

**Symptom.** Heavy ROCm compute (large matrix multiplies, TRELLIS.2) makes the GPU reset; the
kernel log shows `MES failed to respond to msg=REMOVE_QUEUE` … `GPU reset begin` and PyTorch fails
with `unspecified launch failure`. Other processes using the GPU are interrupted too.

**Cause.** A known firmware problem of the MES scheduler on GC 11.0.1
([ROCm/TheRock#9253](https://github.com/ROCm/TheRock/issues/9253)). No user-space workaround fixes it.

**Fix that worked here** (Ubuntu 26.04, kernel 7.0, ROCm 10.2 pip): both of
1. newer GC 11.0.1 firmware from upstream linux-firmware (MES 0x86 → 0x96);
2. kernel parameter `amdgpu.cwsr_enable=0`.

After the fix: zero resets on 8192×8192 matrix-multiply stress tests (hipBLAS and hipBLASLt) and on
hours of TRELLIS.2 generations.

```bash
./fetch-firmware.sh          # downloads the pinned files and checks SHA256SUMS
sudo bash install-fix.sh     # installs into /lib/firmware/updates + GRUB drop-in, then reboot
sudo bash install-fix.sh --rollback   # undo everything (then reboot)
```

`files.txt` lists the files, `SOURCE.txt` the linux-firmware commit, `SHA256SUMS` their hashes.
Check your distribution first: if its `linux-firmware` already ships MES ≥ 0x94 for GC 11.0.1 you
may only need the kernel parameter.
