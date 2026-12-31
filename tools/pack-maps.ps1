# Convert the first public frame of each match to WebP at its native size.
# Requires tools/export.py's public CSV, ffmpeg with libwebp, and ffprobe.
[CmdletBinding()]
param([string]$ZipPath = (Join-Path $PSScriptRoot '../../work/capture_catalog/public-v1/ring-console-map-captures-v1.zip'))

$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.IO.Compression.FileSystem
$site = Split-Path -Parent $PSScriptRoot
$manifest = Join-Path $site 'archive/files/map-captures/frames.csv'
$maps = Join-Path $site 'maps'
$ffmpeg = (Get-Command ffmpeg.exe -CommandType Application).Source
$ffprobe = (Get-Command ffprobe.exe -CommandType Application).Source
$expectedZip = '2745ac532b9208d82685723c36ffd945c366ab1a1a7a1c37602f85b19e4391be'
if ((Get-FileHash -LiteralPath $ZipPath -Algorithm SHA256).Hash -ne $expectedZip) {
    throw 'Not the published ring-console-map-captures-v1.zip'
}
$frames = @(Import-Csv -LiteralPath $manifest | Where-Object pair -CEQ 'R1-R2')
if ($frames.Count -ne 48 -or ($frames.match_id | Sort-Object -Unique).Count -ne 48) {
    throw 'Expected exactly 48 unique first frames'
}

function Get-EntryHash($Entry) {
    $stream = $Entry.Open()
    try { (Get-FileHash -InputStream $stream -Algorithm SHA256).Hash }
    finally { $stream.Dispose() }
}

function Convert-Frame($Entry) {
    # Binary streams avoid any PowerShell text encoding and extracting the ZIP.
    $encoder = [Diagnostics.Process]::new()
    $encoder.StartInfo.FileName = $ffmpeg
    $encoder.StartInfo.Arguments = '-hide_banner -loglevel error -f image2pipe -c:v png -i pipe:0 -frames:v 1 -c:v libwebp -quality 82 -f webp pipe:1'
    $encoder.StartInfo.UseShellExecute = $false
    $encoder.StartInfo.CreateNoWindow = $true
    $encoder.StartInfo.RedirectStandardInput = $true
    $encoder.StartInfo.RedirectStandardOutput = $true
    $buffer = [IO.MemoryStream]::new()
    $stream = $Entry.Open()
    try {
        [void]$encoder.Start()
        $read = $encoder.StandardOutput.BaseStream.CopyToAsync($buffer)
        try { $stream.CopyTo($encoder.StandardInput.BaseStream) }
        finally { $encoder.StandardInput.Close() }
        $encoder.WaitForExit()
        $read.Wait()
        if ($encoder.ExitCode -ne 0 -or $buffer.Length -lt 12) {
            throw "Encoding failed for $($Entry.FullName)"
        }
        return ,$buffer.ToArray()
    } finally {
        $stream.Dispose()
        $buffer.Dispose()
        $encoder.Dispose()
    }
}

$bundle = [IO.Compression.ZipFile]::OpenRead((Resolve-Path -LiteralPath $ZipPath).Path)
try {
    if ((Get-EntryHash $bundle.GetEntry('frames.csv')) -ne (Get-FileHash -LiteralPath $manifest).Hash) {
        throw 'Public manifest does not match ZIP'
    }
    foreach ($frame in $frames) {
        $id = $frame.match_id
        if ($id -cnotmatch '^(WE|ED|SP)-[0-9]{4}$' -or $frame.path -cnotlike "*/$id/R1-R2.png" -or
            (Get-EntryHash $bundle.GetEntry($frame.path)) -ne $frame.sha256) {
            throw "Invalid frame or checksum: $id"
        }
    }
    $folder = [IO.Directory]::CreateDirectory($maps)
    if ($folder.Attributes -band [IO.FileAttributes]::ReparsePoint) { throw 'Unsafe output directory' }
    foreach ($frame in $frames) {
        $id = $frame.match_id
        $output = Join-Path $maps "$id.webp"
        $bytes = Convert-Frame $bundle.GetEntry($frame.path)
        if (Test-Path -LiteralPath $output) {
            $existing = [IO.File]::ReadAllBytes($output)
            if (![Linq.Enumerable]::SequenceEqual($existing, $bytes)) {
                throw "Refusing to overwrite a different file: $output"
            }
        } else {
            $file = [IO.File]::Open($output, [IO.FileMode]::CreateNew)
            try { $file.Write($bytes, 0, $bytes.Length) }
            finally { $file.Dispose() }
        }
        $info = & $ffprobe -v error -select_streams v:0 -show_entries stream=codec_name,width,height -of csv=p=0 $output
        if ($LASTEXITCODE -ne 0 -or $info -ne "webp,$($frame.width),$($frame.height)") {
            throw "Wrong format or dimensions: $output"
        }
    }
    Get-ChildItem -LiteralPath $maps -File -Filter '*.webp' | Measure-Object Length -Sum -Maximum -Minimum
} finally {
    $bundle.Dispose()
}
