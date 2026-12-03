# 在服务器项目目录里执行一条命令（省得每次手打 cd）。
#
#   powershell -ExecutionPolicy Bypass -File scripts\ssh_run.ps1 -Server gpu-node `
#       -SshConfig ~/.ssh/config -Command "nvidia-smi"
#
# 注意 gpu-node 的坑：一条 ssh 命令里不要嵌带引号的 python -c，引号会被吞。
# 复杂逻辑请写成 .sh 放到服务器上再 bash 执行。

[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$Server,
    [string]$RemoteRoot = '~/birddrone_2026',
    [int]$Port = 22,
    [string]$SshConfig = '',
    [Parameter(Mandatory = $true)][string]$Command
)

$ErrorActionPreference = 'Stop'
$conn = @()
if ($SshConfig) { $conn += @('-F', $SshConfig) }

$inner = 'cd {0} && {1}' -f $RemoteRoot, $Command
Write-Host "[ssh] $Server :: $inner" -ForegroundColor DarkGray
& ssh @conn -p $Port $Server $inner
exit $LASTEXITCODE
