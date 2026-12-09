; Instalador de "Analizar VUS" (Inno Setup 6: https://jrsoftware.org/isinfo.php)
[Setup]
AppName=Analizar VUS
AppVersion=0.2.0
AppPublisher=Centro de Investigacion en Neurociencias, Universidad de Costa Rica
DefaultDirName={autopf}\AnalizarVUS
DefaultGroupName=Analizar VUS
OutputDir=instalador
OutputBaseFilename=AnalizarVUS_instalador
Compression=lzma2/ultra64
SolidCompression=yes
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequiredOverridesAllowed=dialog
[Languages]
Name: "spanish"; MessagesFile: "compiler:Languages\Spanish.isl"
[Tasks]
Name: "desktopicon"; Description: "Crear un acceso directo en el escritorio"
[Files]
Source: "dist\AnalizarVUS\*"; DestDir: "{app}"; Flags: recursesubdirs ignoreversion
[Icons]
Name: "{group}\Analizar VUS"; Filename: "{app}\AnalizarVUS.exe"
Name: "{autodesktop}\Analizar VUS"; Filename: "{app}\AnalizarVUS.exe"; Tasks: desktopicon
[Run]
Filename: "{app}\AnalizarVUS.exe"; Description: "Abrir Analizar VUS"; Flags: nowait postinstall skipifsilent
