# Windows counterpart of measure.sh: full generations at 1024 with TRELLIS_DECODE_TILES = each mode.
# usage: powershell -File tests\tiling\measure.ps1 OUTDIR IMAGEDIR [images] [modes]
param([string]$Out, [string]$Img, [string[]]$Images = @("bonsai", "bowl_durankulak", "birdcage"), [string[]]$Modes = @("auto", "off"))
$Repo = (Resolve-Path "$PSScriptRoot\..\..").Path
New-Item -ItemType Directory -Force -Path $Out | Out-Null
foreach ($im in ($Images -join ",").Split(",")) {
  foreach ($mode in ($Modes -join ",").Split(",")) {
    $o = Join-Path $Out "$im-$mode"
    New-Item -ItemType Directory -Force -Path $o | Out-Null
    $env:TRELLIS_DECODE_TILES = $mode
    $t = Get-Date
    & python "$Repo\generate.py" "$Img\$im.jpg" "$o\output.glb" --pipeline 1024 --seed 42 --report "$o\report.json" *> "$o\gen.log"
    $rc = $LASTEXITCODE
    $s = [int]((Get-Date) - $t).TotalSeconds
    "$im $mode rc=$rc ${s}s" | Tee-Object -Append -FilePath (Join-Path $Out "summary.txt")
  }
}
