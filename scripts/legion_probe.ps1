# Run this as Administrator (right-click > Run with PowerShell as admin, or from an elevated terminal).
# It only READS the Lenovo EC mode; no changes are made.

if (-not ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    Write-Host "NOT ADMIN: Lenovo WMI (root\WMI LENOVO_GAMEZONE_DATA) is access-denied. Re-run as Administrator." -ForegroundColor Red
    exit 1
}

$cls = Get-CimClass -Namespace root\WMI -ClassName LENOVO_GAMEZONE_DATA
Write-Host "methods:" ($cls.CimClassMethods.Keys | Sort-Object)

$o = Get-CimInstance -Namespace root\WMI -ClassName LENOVO_GAMEZONE_DATA

foreach ($m in @("GetThermalMode", "GetSmartFanMode", "GetFeatureStatus")) {
    if ($cls.CimClassMethods.Keys -contains $m) {
        try {
            $r = Invoke-CimMethod -InputObject $o -MethodName $m
            Write-Host "$m -> $($r | ConvertTo-Json -Compress)"
        } catch { Write-Host "$m failed: $($_.Exception.Message)" }
    }
}

# Known mapping for many Legion models (verify with the output above before using):
#   SetSmartFanMode: 0=auto, 1=performance(beast), 2=quiet?  (varies by model)
#   SetThermalMode : 1=quiet, 2=balanced(intelligent), 3=performance
# Example (only after confirming values):
#   Invoke-CimMethod -InputObject $o -MethodName SetSmartFanMode -Arguments @{Data = [byte]1}
