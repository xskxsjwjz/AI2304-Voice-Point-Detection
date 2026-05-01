param(
    [Parameter(Mandatory=$true)]
    [string]$StudentId,
    [Parameter(Mandatory=$true)]
    [string]$StudentName
)

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$zipName = "Project1-$StudentId-$StudentName.zip"
$zipPath = Join-Path $root $zipName

if (Test-Path $zipPath) {
    Remove-Item $zipPath -Force
}

$items = @(
    (Join-Path $root "task1"),
    (Join-Path $root "task2"),
    (Join-Path $root "report")
)

Compress-Archive -Path $items -DestinationPath $zipPath
Write-Output "Created: $zipPath"
