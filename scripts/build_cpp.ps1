# Configures and builds the C++ side on Windows.
#
#   .\scripts\build_cpp.ps1
#   .\scripts\build_cpp.ps1 -BuildType Debug
#   .\scripts\build_cpp.ps1 -Clean
#   .\scripts\build_cpp.ps1 -VcpkgRoot C:\vcpkg
#
# Runs from any PowerShell prompt: the Visual Studio developer environment is
# loaded automatically through vswhere, which is what puts cl.exe, cmake and
# ninja on PATH. Dependencies are picked up from vcpkg when it is available,
# otherwise from OpenCV_DIR or the default CMake search paths.

[CmdletBinding()]
param(
    [ValidateSet('Debug', 'Release', 'RelWithDebInfo', 'MinSizeRel')]
    [string]$BuildType = 'Release',

    [string]$BuildDir = 'build',

    # Root of a vcpkg checkout. Defaults to $env:VCPKG_ROOT, then C:\vcpkg.
    [string]$VcpkgRoot = $env:VCPKG_ROOT,

    [string]$VcpkgTriplet = 'x64-windows',

    # Only used when vcpkg is not available.
    [string]$OpenCVDir = $env:OpenCV_DIR,

    [switch]$Clean
)

$ErrorActionPreference = 'Stop'

function Import-VisualStudioEnvironment {
    if ($env:VSCMD_ARG_TGT_ARCH -eq 'x64' -and (Get-Command cl -ErrorAction SilentlyContinue)) {
        Write-Host 'Visual Studio environment already active' -ForegroundColor DarkGray
        return
    }

    $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
    if (-not (Test-Path $vswhere)) {
        throw "vswhere.exe not found at '$vswhere'. Install Visual Studio with the 'Desktop development with C++' workload."
    }

    $installPath = & $vswhere -latest -products * `
        -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 `
        -property installationPath
    if (-not $installPath) {
        throw 'No Visual Studio installation with the x64 MSVC toolset was found.'
    }

    $vcvars = Join-Path $installPath 'VC\Auxiliary\Build\vcvars64.bat'
    if (-not (Test-Path $vcvars)) {
        throw "vcvars64.bat not found at '$vcvars'."
    }

    Write-Host "Loading developer environment from $installPath" -ForegroundColor DarkGray

    # Run vcvars in a child cmd and copy the resulting variables into this session.
    cmd /c "`"$vcvars`" >nul 2>&1 && set" | ForEach-Object {
        $separator = $_.IndexOf('=')
        if ($separator -gt 0) {
            $name = $_.Substring(0, $separator)
            $value = $_.Substring($separator + 1)
            Set-Item -Path "env:$name" -Value $value
        }
    }

    if (-not (Get-Command cl -ErrorAction SilentlyContinue)) {
        throw 'Failed to initialise the Visual Studio environment: cl.exe is still not on PATH.'
    }
}

function Resolve-VcpkgToolchain {
    param([string]$Root)

    $candidates = @()
    if ($Root) { $candidates += $Root }
    $candidates += 'C:\vcpkg'

    foreach ($candidate in $candidates) {
        $toolchain = Join-Path $candidate 'scripts\buildsystems\vcpkg.cmake'
        if (Test-Path $toolchain) { return $toolchain }
    }
    return $null
}

$repoRoot = Split-Path -Parent $PSScriptRoot
Push-Location $repoRoot
try {
    Import-VisualStudioEnvironment

    if ($Clean -and (Test-Path $BuildDir)) {
        Write-Host "Removing $BuildDir" -ForegroundColor Yellow
        Remove-Item -Recurse -Force $BuildDir
    }

    $configureArgs = @('-S', '.', '-B', $BuildDir, "-DCMAKE_BUILD_TYPE=$BuildType")

    if (Get-Command ninja -ErrorAction SilentlyContinue) {
        $configureArgs += @('-G', 'Ninja')
    }

    $toolchain = Resolve-VcpkgToolchain -Root $VcpkgRoot
    if ($toolchain) {
        Write-Host "Using vcpkg toolchain $toolchain" -ForegroundColor DarkGray
        $configureArgs += "-DCMAKE_TOOLCHAIN_FILE=$toolchain"
        $configureArgs += "-DVCPKG_TARGET_TRIPLET=$VcpkgTriplet"
    }
    elseif ($OpenCVDir) {
        Write-Host "Using OpenCV_DIR $OpenCVDir" -ForegroundColor DarkGray
        $configureArgs += "-DOpenCV_DIR=$OpenCVDir"
    }

    Write-Host "Configuring ($BuildType)" -ForegroundColor Cyan
    cmake @configureArgs
    if ($LASTEXITCODE -ne 0) { throw "CMake configuration failed with exit code $LASTEXITCODE." }

    Write-Host 'Building' -ForegroundColor Cyan
    cmake --build $BuildDir --config $BuildType --parallel
    if ($LASTEXITCODE -ne 0) { throw "Build failed with exit code $LASTEXITCODE." }

    $exe = Get-ChildItem -Path $BuildDir -Filter 'video_pipeline.exe' -Recurse -ErrorAction SilentlyContinue |
        Select-Object -First 1
    if ($exe) {
        Write-Host "Done. Built $($exe.FullName)" -ForegroundColor Green
    }
    else {
        Write-Host "Done. Binaries are in $BuildDir\bin" -ForegroundColor Green
    }
}
finally {
    Pop-Location
}
