# 以管理员身份启动 Research Graph（main.py）。会弹出 UAC，需在窗口中点「是」。
# 说明：一般运行不需要管理员；仅当你遇到权限/策略限制时可试。
Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
$py = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) {
    $py = "python"
}

$isAdmin = (
    [Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()
).IsInRole([Security.Principal.WindowsBuiltinRole]::Administrator)

if (-not $isAdmin) {
    $self = $MyInvocation.MyCommand.Path
    Start-Process powershell.exe -Verb RunAs -ArgumentList @(
        "-NoProfile",
        "-ExecutionPolicy", "Bypass",
        "-File", "`"$self`""
    )
    exit 0
}

Set-Location $root
Write-Host "已提升为管理员，工作目录: $root" -ForegroundColor Green
& $py main.py
