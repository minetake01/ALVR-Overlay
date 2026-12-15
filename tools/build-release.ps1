<#
.SYNOPSIS
    Build ALVR-Overlay streamer (Windows) and/or client (Android APK) in release mode.

.DESCRIPTION
    Wraps `cargo xtask` with automatic ANDROID_NDK_ROOT / JAVA_HOME discovery. Normal
    builds preserve streamer user data (session, overlay settings and downloaded voice
    models); `-Package` produces a clean distribution and does not preserve local data.

.EXAMPLE
    .\tools\build-release.ps1                    # Build both streamer and client (--release)
    .\tools\build-release.ps1 -StreamerOnly      # Build PC streamer + dashboard only
    .\tools\build-release.ps1 -ClientOnly -Install  # Build APK and adb install to Quest
    .\tools\build-release.ps1 -Package           # Distribution profile + zip archive

.NOTES
    With -Install, the target device is chosen by -DeviceSerial, otherwise by the serial
    written in `tools\device-serial` (git-ignored, optional).
    If neither is given, `adb install` runs without `-s` as before.
#>
[CmdletBinding()]
param(
    [switch]$StreamerOnly,
    [switch]$ClientOnly,
    [switch]$Package,
    [switch]$Install,
    [switch]$CleanConfig,
    [string]$DeviceSerial
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

if ($StreamerOnly -and $ClientOnly) {
    throw "Cannot specify both -StreamerOnly and -ClientOnly."
}

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$BuildStreamer = -not $ClientOnly
$BuildClient = -not $StreamerOnly

function Resolve-AndroidEnv {
    if (-not $env:ANDROID_NDK_ROOT -or -not (Test-Path $env:ANDROID_NDK_ROOT)) {
        $sdkRoot = if ($env:ANDROID_HOME) { $env:ANDROID_HOME } elseif ($env:ANDROID_SDK_ROOT) { $env:ANDROID_SDK_ROOT } else { Join-Path $env:LOCALAPPDATA "Android\Sdk" }
        $ndkParent = Join-Path $sdkRoot "ndk"
        if (-not (Test-Path $ndkParent)) {
            throw "ANDROID_NDK_ROOT is not set and '$ndkParent' was not found."
        }
        $preferred = Join-Path $ndkParent "26.1.10909125"
        if (Test-Path $preferred) {
            $env:ANDROID_NDK_ROOT = $preferred
        } else {
            $latest = Get-ChildItem -Path $ndkParent -Directory | Sort-Object Name -Descending | Select-Object -First 1
            if (-not $latest) {
                throw "No NDK versions found under '$ndkParent'."
            }
            $env:ANDROID_NDK_ROOT = $latest.FullName
        }
    }

    if (-not $env:JAVA_HOME -or -not (Test-Path $env:JAVA_HOME)) {
        $jdk = Get-ChildItem -Path "C:\Program Files\Java" -Directory -Filter "jdk-21*" -ErrorAction SilentlyContinue |
            Sort-Object Name -Descending |
            Select-Object -First 1
        if (-not $jdk) {
            $jdk = Get-ChildItem -Path "C:\Program Files\Eclipse Adoptium" -Directory -Filter "jdk-21*" -ErrorAction SilentlyContinue |
                Sort-Object Name -Descending |
                Select-Object -First 1
        }
        if (-not $jdk) {
            throw "JAVA_HOME is not set and no JDK 21 installation was found."
        }
        $env:JAVA_HOME = $jdk.FullName
    }

    Write-Host "Using ANDROID_NDK_ROOT = $env:ANDROID_NDK_ROOT" -ForegroundColor DarkGray
    Write-Host "Using JAVA_HOME        = $env:JAVA_HOME" -ForegroundColor DarkGray
}

function Invoke-Checked {
    param([string]$FilePath, [string[]]$Arguments)
    Write-Host ">> $FilePath $($Arguments -join ' ')" -ForegroundColor Cyan
    & $FilePath @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed with exit code ${LASTEXITCODE}: $FilePath $($Arguments -join ' ')"
    }
}

Push-Location $RepoRoot
try {
    if ($BuildStreamer) {
        if ($Package) {
            Invoke-Checked "cargo" @("xtask", "package-streamer")
        } else {
            $argsList = @("xtask", "build-streamer", "--release")
            if (-not $CleanConfig) {
                $argsList += "--keep-config"
            }
            Invoke-Checked "cargo" $argsList
        }
    }

    if ($BuildClient) {
        Resolve-AndroidEnv
        if ($Package) {
            Invoke-Checked "cargo" @("xtask", "package-client")
        } else {
            Invoke-Checked "cargo" @("xtask", "build-client", "--release")
        }
    }

    if ($Install) {
        $apk = Join-Path $RepoRoot "build\alvr_client_android\alvr_client_android.apk"
        if (-not (Test-Path $apk)) {
            throw "APK not found at '$apk'. Build the client first."
        }
        if (-not $DeviceSerial) {
            # Default device serial from the git-ignored file `tools\device-serial`.
            $serialFile = Join-Path $PSScriptRoot "device-serial"
            if (Test-Path $serialFile) {
                $line = (Get-Content -Path $serialFile -Raw -Encoding UTF8).Trim()
                if ($line) {
                    $DeviceSerial = $line
                    Write-Host "Using device serial from tools\device-serial: $DeviceSerial" -ForegroundColor DarkGray
                }
            }
        }
        $adbArgs = @()
        if ($DeviceSerial) {
            $adbArgs += @("-s", $DeviceSerial)
        }
        $adbArgs += @("install", "-r", $apk)
        Invoke-Checked "adb" $adbArgs
    }

    Write-Host ""
    Write-Host "Release build completed." -ForegroundColor Green
    if ($BuildStreamer) {
        Write-Host "  Streamer : $(Join-Path $RepoRoot 'build\alvr_streamer_windows')"
    }
    if ($BuildClient) {
        Write-Host "  Client   : $(Join-Path $RepoRoot 'build\alvr_client_android\alvr_client_android.apk')"
    }
} finally {
    Pop-Location
}
