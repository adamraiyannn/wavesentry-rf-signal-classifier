param([Parameter(ValueFromRemainingArguments = $true)]$RemainingArgs)
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
& "$ScriptDir\.venv\Scripts\python.exe" "$ScriptDir\gui_dashboard_v8.py" @RemainingArgs
