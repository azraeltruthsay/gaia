# Build gaia-hostbridge.exe with the .NET Framework 4 compiler that ships with Windows.
# Output: %LOCALAPPDATA%\gaia-hostbridge\gaia-hostbridge.exe (binaries stay out of the repo).
$ErrorActionPreference = 'Stop'
$csc = "$env:WINDIR\Microsoft.NET\Framework64\v4.0.30319\csc.exe"
$fw  = "$env:WINDIR\Microsoft.NET\Framework64\v4.0.30319"
$out = Join-Path $env:LOCALAPPDATA 'gaia-hostbridge'
New-Item -ItemType Directory -Force $out | Out-Null
$exe = Join-Path $out 'gaia-hostbridge.exe'
# A running copy locks the exe; stop it first.
Get-Process gaia-hostbridge -ErrorAction SilentlyContinue | Stop-Process -Force
& $csc /nologo /target:winexe /platform:x64 /optimize+ /out:$exe `
    /r:System.dll /r:System.Drawing.dll /r:System.Windows.Forms.dll "/r:$fw\System.Web.Extensions.dll" `
    (Join-Path $PSScriptRoot 'HostBridge.cs')
if ($LASTEXITCODE -ne 0) { throw "csc failed ($LASTEXITCODE)" }
"built $exe"
