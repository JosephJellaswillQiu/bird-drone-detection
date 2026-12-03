# 把本项目目录推到 GPU 服务器上的独立文件夹，并做防冲突检查。
#
#   powershell -ExecutionPolicy Bypass -File scripts\deploy.ps1 -Server gpu-node -SshConfig ~/.ssh/config
#   powershell -ExecutionPolicy Bypass -File scripts\deploy.ps1 -Server x@y -RemoteRoot '~/proj' -DryRun
#
# 安全设计：
#   1) 目标目录非空且没有 .birddrone_project 标记 → 直接中止，绝不覆盖已有项目；
#   2) 只上传代码与配置，data/ runs/ .venv/ logs/ 一律不传（数据集在服务器上现下）；
#   3) 先打包成 tar 再 scp，避免 PowerShell 管道把二进制流当文本截断。
#
# 注意：本文件必须保存为 UTF-8 with BOM，否则 Windows PowerShell 5.1 会按 GBK 解析导致乱码。

[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$Server,
    [string]$RemoteRoot = '~/birddrone_2026',
    [int]$Port = 22,
    [string]$SshConfig = '',
    [switch]$DryRun
)

$ErrorActionPreference = 'Stop'
$LocalRoot = Split-Path -Parent $PSScriptRoot

foreach ($cmd in 'ssh', 'scp', 'tar') {
    if (-not (Get-Command $cmd -ErrorAction SilentlyContinue)) {
        throw "缺少命令 $cmd（Windows 10+ 自带 OpenSSH 客户端与 tar，请在 设置-应用-可选功能 里安装）"
    }
}
if ($SshConfig -and -not (Test-Path $SshConfig)) {
    throw "找不到 ssh 配置文件 $SshConfig"
}

$conn = @()
if ($SshConfig) { $conn += @('-F', $SshConfig) }

function Invoke-Remote([string]$text) {
    if ($DryRun) {
        Write-Host "[dry-run] ssh $Server `"$text`"" -ForegroundColor DarkGray
        return ''
    }
    $out = & ssh @conn -p $Port -o BatchMode=yes $Server $text 2>&1 | Out-String
    return $out.Trim()
}

Write-Host "== 连接服务器 $Server" -ForegroundColor Cyan
$remoteHome = Invoke-Remote 'echo $HOME'
if (-not $DryRun -and -not $remoteHome) {
    throw "ssh 连不上 $Server。先在本机确认能免密登录：ssh $Server hostname"
}
$root = $RemoteRoot
if ($remoteHome) {
    if ($root.StartsWith('~/')) { $root = $remoteHome + '/' + $root.Substring(2) }
    elseif ($root -eq '~') { $root = $remoteHome }
}
Write-Host "== 远端目录 $root"

# --- 防冲突 -------------------------------------------------------------
$guard = 'if [ -d {0} ] && [ -n "$(ls -A {0} 2>/dev/null)" ] && [ ! -f {0}/.birddrone_project ]; then echo CONFLICT; else echo OK; fi' -f $root
$verdict = Invoke-Remote $guard
if ($verdict -match 'CONFLICT') {
    Write-Host ""
    Write-Host "远端目录已存在、非空、且不是本项目目录：" -ForegroundColor Red
    Write-Host "  $root"
    Write-Host "为免覆盖你已有的项目，部署已中止。换一个目录："
    Write-Host "  -RemoteRoot '~/birddrone_2026b'"
    exit 2
}
Write-Host "== 防冲突检查通过（目录为空 / 已是本项目）" -ForegroundColor Green

# --- 打包 ---------------------------------------------------------------
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
$tarball = Join-Path $env:TEMP "birddrone_deploy_$stamp.tar.gz"
$excludes = @(
    '--exclude=./data', '--exclude=./runs', '--exclude=./logs', '--exclude=./results',
    '--exclude=./.venv', '--exclude=./.git', '--exclude=./tests/_smoke',
    '--exclude=*/__pycache__', '--exclude=*.pyc', '--exclude=*.pt', '--exclude=*.pth'
)
Write-Host "== 打包 $tarball"
& tar -czf $tarball @excludes -C $LocalRoot .
if ($LASTEXITCODE -ne 0) { throw "tar 打包失败" }
$sizeMB = [math]::Round((Get-Item $tarball).Length / 1MB, 2)
Write-Host "   包大小 $sizeMB MB"

# --- 建目录 + 上传 + 解包 ----------------------------------------------
$mkdir = 'mkdir -p {0}/data/raw {0}/data/stage {0}/data/processed {0}/runs {0}/logs {0}/results' -f $root
Invoke-Remote $mkdir | Out-Null

if ($DryRun) {
    Write-Host "[dry-run] scp -P $Port $tarball ${Server}:${root}/_deploy.tar.gz" -ForegroundColor DarkGray
} else {
    Write-Host "== 上传"
    & scp @conn -P $Port $tarball "${Server}:${root}/_deploy.tar.gz"
    if ($LASTEXITCODE -ne 0) { throw "scp 上传失败" }
}

$unpack = 'cd {0} && tar xzf _deploy.tar.gz && rm -f _deploy.tar.gz && printf "project=birddrone\ncreated=%s\n" "$(date -Iseconds)" > {0}/.birddrone_project && echo UNPACKED' -f $root
Invoke-Remote $unpack | Out-Null
Remove-Item $tarball -Force -ErrorAction SilentlyContinue

Write-Host ""
Write-Host "部署完成。" -ForegroundColor Green
Write-Host "服务器上执行："
Write-Host "  ssh $Server"
Write-Host "  cd $root"
Write-Host "  bash scripts/setup_env.sh"
