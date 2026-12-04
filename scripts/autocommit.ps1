# Auto-commit helper: commits and pushes any change in the repo.
$repo = "D:\deepseek\zh-common-sense-corpus"
Set-Location $repo
New-Item -ItemType Directory -Force -Path logs | Out-Null
$status = git status --porcelain
if (-not $status) {
    Add-Content -Path logs\autocommit.log -Value "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') clean"
    exit 0
}
git add -A
git -c user.name=useosc -c user.email=992383472@qq.com commit -q -m "chore: auto-commit $(Get-Date -Format 'yyyy-MM-dd HH:mm')"
git push -q origin main
Add-Content -Path logs\autocommit.log -Value "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') committed $(git rev-parse --short HEAD)"
