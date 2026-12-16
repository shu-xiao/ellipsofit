; Inno Setup 6 script for ellipsofit Windows 7 SP1+ x64 standalone installer
; Default install path: {localappdata}\ellipsofit (no admin rights needed; users can edit .py / index.html directly)
;
; Prerequisites before compiling with ISCC.exe:
;   1. Run build_win7_portable.ps1 (populates dist\ellipsofit\ with python\, browser\, ellipsometry\, webapp\, materials\, ellipsofit.exe)
;   2. Optional: place VC++ 2015-2019 Redistributable (x64) at dist\redist\vc_redist.x64.exe

#define MyAppName      "ellipsofit"
#define MyAppVersion   "0.1.0"
#define MyAppPublisher "ellipsofit"
#define MyAppURL       "https://github.com/shu-xiao/ellipsofit"
#define MyAppExeName   "ellipsofit.exe"

[Setup]
AppId={{7F6F5F31-9B18-4D2E-9F53-8E5E2A0B8A11}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher={#MyAppPublisher}
AppPublisherURL={#MyAppURL}
DefaultDirName={localappdata}\{#MyAppName}
DefaultGroupName={#MyAppName}
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64
ArchitecturesInstallIn64BitMode=x64
MinVersion=6.1sp1
OutputDir=dist
OutputBaseFilename=ellipsofit-setup-win7-x64
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern

[Languages]
Name: "chinesetrad"; MessagesFile: "compiler:Languages\ChineseTraditional.isl"
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
Source: "dist\ellipsofit\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
; Bundle VC++ 2015-2019 x64 runtime if present (needed on unpatched Win7 SP1 lacking UCRT)
Source: "dist\redist\vc_redist.x64.exe"; DestDir: "{tmp}"; Flags: deleteafterinstall skipifsourcedoesntexist

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; WorkingDir: "{app}"
Name: "{group}\解除安裝 {#MyAppName}"; Filename: "{uninstallexe}"
Name: "{userdesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; WorkingDir: "{app}"; Tasks: desktopicon

[Run]
Filename: "{tmp}\vc_redist.x64.exe"; Parameters: "/install /quiet /norestart"; StatusMsg: "正在安裝 Visual C++ Runtime (UCRT)..."; Check: NeedsUCRT; Flags: skipifdoesntexist waituntilterminated
Filename: "{app}\{#MyAppExeName}"; Description: "立即啟動 {#MyAppName}"; Flags: nowait postinstall skipifsilent

[Code]
function NeedsUCRT: Boolean;
begin
  Result := not FileExists(ExpandConstant('{sys}\ucrtbase.dll'));
end;
