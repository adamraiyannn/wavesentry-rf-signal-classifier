param([Parameter(ValueFromRemainingArguments = $true)]$RemainingArgs)
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
& "$ScriptDir\.venv\Scripts\python.exe" "$ScriptDir\mock_sdr_stream.py" @RemainingArgs
