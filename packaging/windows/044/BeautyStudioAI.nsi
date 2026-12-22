; -*- coding: utf-8 -*-
Unicode true
!include "MUI2.nsh"
!include "FileFunc.nsh"
!include "LogicLib.nsh"
!include "Sections.nsh"
!include "x64.nsh"
!include "WinVer.nsh"
Name "BEAUTY STUDIO AI 0.44.0 — прототип"
OutFile "${OUTPUT}"
InstallDir "$LOCALAPPDATA\BeautyStudioAI\Application\0.44.0"
RequestExecutionLevel user
ManifestDPIAware true
SetCompressor /SOLID zlib
ShowInstDetails show
ShowUninstDetails show
VIProductVersion "0.44.0.1"
VIAddVersionKey "ProductName" "BEAUTY STUDIO AI"
VIAddVersionKey "FileDescription" "Offline prototype installer"
VIAddVersionKey "FileVersion" "0.44.0.1"
VIAddVersionKey "LegalCopyright" "BEAUTY STUDIO AI contributors"
Var PanelSelected
Var ScriptFlags
!define UNINSTALL_KEY "Software\Microsoft\Windows\CurrentVersion\Uninstall\BeautyStudioAI-0.44.0"
!define MUI_ABORTWARNING
!define MUI_WELCOMEPAGE_TEXT "Локальный прототип для Windows 10 x64.$\r$\n$\r$\nРаботают AI Skin Mask и Heal по выделению. Остальные модули имеют ограничения или ещё недоступны.$\r$\n$\r$\nПакет содержит Python и базовые модели. Интернет и права администратора для установки не требуются.$\r$\n$\r$\nИнтеграция проверялась с Photoshop 2025. Испытание Photoshop 2021 ещё предстоит."
!insertmacro MUI_PAGE_WELCOME
!insertmacro MUI_PAGE_LICENSE "${LICENSE}"
!insertmacro MUI_PAGE_COMPONENTS
!insertmacro MUI_PAGE_DIRECTORY
!insertmacro MUI_PAGE_INSTFILES
!define MUI_FINISHPAGE_TEXT "Установка завершена.$\r$\n$\r$\nЕсли выбрана панель, перезапустите Photoshop и откройте: Окно → Расширения (устаревшие) → BEAUTY STUDIO AI.$\r$\n$\r$\nПанель прототипа использует пользовательский режим разработки Adobe CEP. Предыдущая панель будет восстановлена при удалении этой установки, если её файлы не изменены.$\r$\n$\r$\nДля работы не требуется отправлять фотографии в облако."
!insertmacro MUI_PAGE_FINISH
!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES
!insertmacro MUI_UNPAGE_FINISH
!insertmacro MUI_LANGUAGE "Russian"

Section "Локальный сервис, исходники и базовые AI-модели" Core
    SectionIn RO
    InitPluginsDir
    SetOutPath "$PLUGINSDIR"
    File /oname=Installer.ps1 "${OPERATIONS}"
    nsExec::ExecToLog '"$WINDIR\Sysnative\WindowsPowerShell\v1.0\powershell.exe" -NoLogo -NoProfile -NonInteractive -ExecutionPolicy Bypass -File "$PLUGINSDIR\Installer.ps1" -Action CheckTarget -Root "$INSTDIR"'
    Pop $0
    ${If} $0 != 0
        SetErrorLevel 1
        Abort "Папка должна быть пустой. Существующие файлы сохранены."
    ${EndIf}
    !include "${PAYLOAD}"
    WriteUninstaller "$INSTDIR\Uninstall.exe"
SectionEnd

Section "Панель Photoshop (CEP)" Panel
    StrCpy $PanelSelected 1
SectionEnd

Section -Register
    StrCpy $ScriptFlags "-SkipPanel"
    ${If} $PanelSelected == 1
        StrCpy $ScriptFlags ""
    ${EndIf}
    nsExec::ExecToLog '"$WINDIR\Sysnative\WindowsPowerShell\v1.0\powershell.exe" -NoLogo -NoProfile -NonInteractive -ExecutionPolicy Bypass -File "$PLUGINSDIR\Installer.ps1" -Action Register -Root "$INSTDIR" $ScriptFlags'
    Pop $0
    ${If} $0 != 0
        SetErrorLevel 1
        Abort "Проверка установки не завершена. Файлы сохранены; см. журнал мастера."
    ${EndIf}
    SetShellVarContext current
    WriteRegStr HKCU "${UNINSTALL_KEY}" "DisplayName" "BEAUTY STUDIO AI 0.44.0 (прототип)"
    WriteRegStr HKCU "${UNINSTALL_KEY}" "DisplayVersion" "0.44.0.1"
    WriteRegStr HKCU "${UNINSTALL_KEY}" "InstallLocation" "$INSTDIR"
    WriteRegStr HKCU "${UNINSTALL_KEY}" "UninstallString" '"$INSTDIR\Uninstall.exe"'
    WriteRegDWORD HKCU "${UNINSTALL_KEY}" "NoModify" 1
    WriteRegDWORD HKCU "${UNINSTALL_KEY}" "NoRepair" 1
    CreateDirectory "$SMPROGRAMS\BEAUTY STUDIO AI 0.44.0"
    CreateShortcut "$SMPROGRAMS\BEAUTY STUDIO AI 0.44.0\Запустить сервис.lnk" "$SYSDIR\WindowsPowerShell\v1.0\powershell.exe" '-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File "$INSTDIR\scripts\Start-Service.ps1"'
    CreateShortcut "$SMPROGRAMS\BEAUTY STUDIO AI 0.44.0\Удалить.lnk" "$INSTDIR\Uninstall.exe"
SectionEnd

Function .onInit
    SetRegView 64
    ${IfNot} ${RunningX64}
        MessageBox MB_OK|MB_ICONSTOP "Требуется Windows x64." /SD IDOK
        SetErrorLevel 1
        Abort
    ${EndIf}
    ${IfNot} ${AtLeastWin10}
        MessageBox MB_OK|MB_ICONSTOP "Требуется Windows 10 или новее." /SD IDOK
        SetErrorLevel 1
        Abort
    ${EndIf}
    StrCpy $PanelSelected 0
    ReadRegStr $0 HKCU "${UNINSTALL_KEY}" "InstallLocation"
    ${If} $0 != ""
        MessageBox MB_OK|MB_ICONSTOP "Версия 0.44.0 уже зарегистрирована. Сначала удалите её через установленный Uninstall.exe." /SD IDOK
        SetErrorLevel 1
        Abort
    ${EndIf}
    ${GetParameters} $0
    ClearErrors
    ${GetOptions} $0 "/NOPANEL" $1
    ${IfNot} ${Errors}
        !insertmacro UnselectSection ${Panel}
    ${EndIf}
FunctionEnd

Function un.onInit
    SetRegView 64
FunctionEnd

Section "Uninstall"
    InitPluginsDir
    SetOutPath "$PLUGINSDIR"
    File /oname=Installer.ps1 "${OPERATIONS}"
    nsExec::ExecToLog '"$WINDIR\Sysnative\WindowsPowerShell\v1.0\powershell.exe" -NoLogo -NoProfile -NonInteractive -ExecutionPolicy Bypass -File "$PLUGINSDIR\Installer.ps1" -Action Unregister -Root "$INSTDIR"'
    Pop $0
    ${If} $0 != 0
        SetErrorLevel 1
        Abort "Удаление остановлено. Данные сохранены; см. журнал мастера."
    ${EndIf}
    ClearErrors
    Delete "$INSTDIR\.installer\panel-restore.json"
    ${If} ${Errors}
        SetErrorLevel 1
        Abort "Не удалось удалить запись восстановления панели. Освободите файл и повторите удаление."
    ${EndIf}
    ClearErrors
    Delete "$INSTDIR\.installer\uninstall-state.json"
    ${If} ${Errors}
        SetErrorLevel 1
        Abort "Не удалось завершить удаление служебных данных. Освободите файл и повторите удаление."
    ${EndIf}
    RMDir "$INSTDIR\.installer"
    ReadRegStr $0 HKCU "${UNINSTALL_KEY}" "InstallLocation"
    ${If} $0 == $INSTDIR
        DeleteRegKey HKCU "${UNINSTALL_KEY}"
    ${EndIf}
    Delete "$SMPROGRAMS\BEAUTY STUDIO AI 0.44.0\Запустить сервис.lnk"
    Delete "$SMPROGRAMS\BEAUTY STUDIO AI 0.44.0\Удалить.lnk"
    RMDir "$SMPROGRAMS\BEAUTY STUDIO AI 0.44.0"
    Delete "$INSTDIR\Uninstall.exe"
    RMDir "$INSTDIR"
SectionEnd
