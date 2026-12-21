# install_shortcuts.ps1 - Start-menu shortcuts for ChonkStream and its notification-area tray (nc_tray.exe).
#
#   .\tools\tray\install_shortcuts.ps1                    Start menu > ChonkStream: "ChonkStream" (start.bat) and
#                                                         "ChonkStream tray" (build\nc_tray.exe)
#   .\tools\tray\install_shortcuts.ps1 -Hotkey Ctrl+Alt+C the tray shortcut passes --hotkey (opens the chat page)
#   .\tools\tray\install_shortcuts.ps1 -LogonTask         also start the TRAY (not the engine) when you log on, with a
#                                                         scheduled task of your account ("ChonkStream tray")
#   .\tools\tray\install_shortcuts.ps1 -Remove            remove the shortcuts and the logon task
#   .\tools\tray\install_shortcuts.ps1 -PrintOnly         print what it would do, change nothing
# Advanced: -TrayExe PATH (default build\nc_tray.exe), -StartMenuDir DIR (default: your Start-menu Programs folder).
#
# Nothing starts with Windows unless -LogonTask is given. The tray itself never loads the model: the engine starts
# only from its menu (or start.bat).
[CmdletBinding()]
param(
    [switch]$LogonTask,
    [switch]$Remove,
    [switch]$PrintOnly,
    [string]$Hotkey = '',
    [string]$TrayExe = '',
    [string]$StartMenuDir = ''
)
$ErrorActionPreference = 'Stop'
$Root = Split-Path (Split-Path $PSScriptRoot)
if (-not $TrayExe) { $TrayExe = Join-Path $Root 'build\nc_tray.exe' }
if (-not $StartMenuDir) { $StartMenuDir = Join-Path ([Environment]::GetFolderPath('Programs')) 'ChonkStream' }
$TaskName = 'ChonkStream tray'
$trayArgs = if ($Hotkey) { "--hotkey $Hotkey" } else { '' }
$links = @(
    @{ Name = 'ChonkStream.lnk'; Target = (Join-Path $Root 'start.bat'); Args = ''; Desc = 'Start ChonkStream and open the chat page' },
    @{ Name = 'ChonkStream tray.lnk'; Target = $TrayExe; Args = $trayArgs; Desc = 'ChonkStream server state in the notification area' }
)

function Write-Do([string]$t) { if ($PrintOnly) { Write-Host "would: $t" } else { Write-Host $t } }

if ($Remove) {
    foreach ($l in $links) {
        $p = Join-Path $StartMenuDir $l.Name
        if (Test-Path -LiteralPath $p) { Write-Do "remove $p"; if (-not $PrintOnly) { Remove-Item -LiteralPath $p } }
    }
    if ((Test-Path -LiteralPath $StartMenuDir) -and -not (Get-ChildItem -LiteralPath $StartMenuDir -Force)) {
        Write-Do "remove the empty folder $StartMenuDir"; if (-not $PrintOnly) { Remove-Item -LiteralPath $StartMenuDir }
    }
    $t = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
    if ($t) { Write-Do "remove the logon task '$TaskName'"; if (-not $PrintOnly) { Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false } }
    Write-Host 'Done.'
    exit 0
}

if (-not (Test-Path -LiteralPath $TrayExe)) { Write-Host "warning: $TrayExe does not exist yet (build it: .\build.ps1 nc_tray)" -ForegroundColor Yellow }
if (-not $PrintOnly) { New-Item -ItemType Directory -Force $StartMenuDir | Out-Null }
$sh = if ($PrintOnly) { $null } else { New-Object -ComObject WScript.Shell }
foreach ($l in $links) {
    $p = Join-Path $StartMenuDir $l.Name
    Write-Do ("shortcut $p -> $($l.Target) $($l.Args)".TrimEnd())
    if ($PrintOnly) { continue }
    $s = $sh.CreateShortcut($p)
    $s.TargetPath = $l.Target
    $s.Arguments = $l.Args
    $s.WorkingDirectory = $Root
    $s.Description = $l.Desc
    $s.Save()
}
if ($LogonTask) {
    Write-Do ("logon task '$TaskName' for $env:USERNAME -> $TrayExe $trayArgs".TrimEnd())
    if (-not $PrintOnly) {
        $a = if ($trayArgs) { New-ScheduledTaskAction -Execute $TrayExe -Argument $trayArgs -WorkingDirectory $Root }
             else { New-ScheduledTaskAction -Execute $TrayExe -WorkingDirectory $Root }
        $tr = New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME
        $st = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -ExecutionTimeLimit ([TimeSpan]::Zero)
        $pr = New-ScheduledTaskPrincipal -UserId $env:USERNAME -LogonType Interactive -RunLevel Limited
        Register-ScheduledTask -TaskName $TaskName -Action $a -Trigger $tr -Settings $st -Principal $pr -Description 'Starts the ChonkStream tray (not the engine) at logon' -Force | Out-Null
    }
}
Write-Host 'Done. Remove everything with: .\tools\tray\install_shortcuts.ps1 -Remove'
