' Start run-server.cmd without a console window. usage: wscript run-hidden.vbs HOST PORT
Set sh = CreateObject("WScript.Shell")
dir = CreateObject("Scripting.FileSystemObject").GetParentFolderName(WScript.ScriptFullName)
sh.Run "cmd /c """"" & dir & "\run-server.cmd"" " & WScript.Arguments(0) & " " & WScript.Arguments(1) & """", 0, False
