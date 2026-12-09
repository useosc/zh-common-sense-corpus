' Run a PowerShell script completely hidden (no console window).
' Usage: wscript.exe //B run_hidden.vbs "C:\path\script.ps1"
Set sh = CreateObject("WScript.Shell")
If WScript.Arguments.Count < 1 Then
    WScript.Quit 1
End If
script = WScript.Arguments(0)
sh.Run "powershell.exe -NoProfile -ExecutionPolicy Bypass -File """ & script & """", 0, False
