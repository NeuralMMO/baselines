/* JevSurvivors.exe: double-click launcher for the Jev survivor live viewer.
 *
 * Finds the KevlerMMO folder (the exe's own folder or up to three folders above it), then
 * starts  .venv\Scripts\pythonw.exe scripts\jev_live.py --idle-exit 120  there, with no
 * console window. jev_live.py opens the browser (or reuses a viewer that is already open)
 * and quits by itself once no page has been open for two minutes.
 *
 * Build: python scripts/build_launcher.py   (zig's C compiler, from `pip install ziglang`)
 */
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <wchar.h>

#define LONG_PATH 2048
#define TITLE L"Jev Survivors"

static int exists(const wchar_t *path) {
	return GetFileAttributesW(path) != INVALID_FILE_ATTRIBUTES;
}

static void fail(const wchar_t *text) {
	MessageBoxW(NULL, text, TITLE, MB_OK | MB_ICONWARNING);
}

int WINAPI wWinMain(HINSTANCE instance, HINSTANCE previous, PWSTR args, int show) {
	(void)instance; (void)previous; (void)args; (void)show;
	wchar_t root[LONG_PATH], script[LONG_PATH], python[LONG_PATH], command[LONG_PATH * 3];
	if (!GetModuleFileNameW(NULL, root, LONG_PATH)) {
		fail(L"Could not find where JevSurvivors.exe is.");
		return 1;
	}
	int found = 0;
	for (int up = 0; up < 4 && !found; up++) {
		wchar_t *slash = wcsrchr(root, L'\\');
		if (!slash) break;
		*slash = 0; /* drop the file name, then one folder per round */
		swprintf(script, LONG_PATH, L"%ls\\scripts\\jev_live.py", root);
		found = exists(script);
	}
	if (!found) {
		fail(L"JevSurvivors.exe must stay inside the KevlerMMO folder (or its build folder):\n"
		     L"it starts scripts\\jev_live.py from there.");
		return 1;
	}
	swprintf(python, LONG_PATH, L"%ls\\.venv\\Scripts\\pythonw.exe", root);
	if (!exists(python)) {
		wchar_t text[LONG_PATH * 2];
		swprintf(text, LONG_PATH * 2,
		         L"The game's Python environment is missing:\n%ls\n\n"
		         L"Set it up once from a terminal in %ls:\n\n"
		         L"uv venv --python 3.10 .venv\n"
		         L"uv pip install --python .venv\\Scripts\\python.exe nmmo==2.1.2",
		         python, root);
		fail(text);
		return 1;
	}
	swprintf(command, LONG_PATH * 3, L"\"%ls\" \"%ls\" --idle-exit 120", python, script);
	STARTUPINFOW startup;
	PROCESS_INFORMATION process;
	ZeroMemory(&startup, sizeof startup);
	startup.cb = sizeof startup;
	ZeroMemory(&process, sizeof process);
	if (!CreateProcessW(python, command, NULL, NULL, FALSE, CREATE_NO_WINDOW, NULL, root, &startup, &process)) {
		wchar_t text[256];
		swprintf(text, 256, L"Could not start the game (Windows error %lu).", GetLastError());
		fail(text);
		return 1;
	}
	CloseHandle(process.hThread);
	CloseHandle(process.hProcess);
	return 0;
}
