"""Запуск и остановка локального сервера Ollama вместе с демо."""

from __future__ import annotations

import atexit
import ctypes
import os
import socket
import subprocess
import time
from ctypes import wintypes

EXE = r"D:\Program Files\Ollama\ollama.exe"
MODELS = r"D:\Program Files\Ollama\models"
HOST = "127.0.0.1"
PORT = 11434

_CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_CREATE_NEW_PROCESS_GROUP = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
_KILL_ON_JOB_CLOSE = 0x2000
_JOB_EXTENDED_LIMIT = 9
_PROCESS_SET_QUOTA = 0x0100
_PROCESS_TERMINATE = 0x0001

_STATE = {
    "proc": None,
    "job": None,
    "hook": False,
    "stopping": False,
    "handler": None,
}


def model_status():
    """Вернуть состояние локальной модели.

    Returns:
        «запущена», если порт 11434 слушается, иначе «выключена».

    Examples:
        >>> result = model_status()
        >>> result in {"запущена", "выключена"}
        True
    """
    if _server_up():
        return "запущена"
    return "выключена"


def start_model():
    """Запустить сервер Ollama на диске D.

    Если порт уже слушается, второй сервер не создаётся.
    Существующий процесс привязывается к демо и завершится
    вместе с ним.

    Returns:
        Короткий текст для экрана: модель запущена, уже была
        запущена, либо сервер не стартовал.

    Notes:
        Процесс получает OLLAMA_MODELS, указывающий на папку
        моделей на диске D. Пример здесь не запускается: вызов
        стартует реальный сервер.
    """
    if not os.path.isfile(EXE):
        return f"Не найден файл {EXE}."
    if not os.path.isdir(MODELS):
        return f"Не найдена папка моделей {MODELS}."
    if _server_up():
        _adopt_listener()
        return "Модель уже запущена."
    env = os.environ.copy()
    env["OLLAMA_MODELS"] = MODELS
    env["OLLAMA_HOST"] = f"{HOST}:{PORT}"
    try:
        proc = subprocess.Popen(
            [EXE, "serve"],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=_CREATE_NO_WINDOW | _CREATE_NEW_PROCESS_GROUP,
        )
    except OSError as error:
        return f"Не удалось запустить модель: {error}."
    _STATE["proc"] = proc
    _assign_handle(proc._handle)
    if _wait_port(True, proc, 20):
        return "Модель запущена."
    code = proc.poll()
    return f"Сервер не запустился. Код {code}."


def stop_model():
    """Остановить сервер Ollama.

    Returns:
        «Модель остановлена.», «Модель уже была выключена.»
        или текст, что остановить не удалось.

    Notes:
        Завершает ollama.exe, в том числе сервер, запущенный
        вне демо. Пример здесь не запускается: вызов гасит
        реальный сервер.
    """
    if _STATE["stopping"]:
        return "Модель останавливается."
    _STATE["stopping"] = True
    try:
        was_up = _server_up()
        proc = _STATE["proc"]
        _STATE["proc"] = None
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
        subprocess.run(
            ["taskkill", "/IM", "ollama.exe", "/F"],
            capture_output=True,
            creationflags=_CREATE_NO_WINDOW,
        )
        if not was_up and not _server_up():
            return "Модель уже была выключена."
        if _wait_port(False, None, 8):
            return "Модель остановлена."
        return "Не удалось остановить модель."
    finally:
        _STATE["stopping"] = False


def install_exit_hook():
    """Выключить модель, когда процесс демо завершается.

    Notes:
        Повторный вызов ничего не регистрирует. Срабатывает
        и при закрытии окна консоли, и при обычном выходе.
    """
    if _STATE["hook"]:
        return
    _STATE["job"] = _create_job()
    atexit.register(stop_model)
    _install_ctrl_handler()
    _STATE["hook"] = True


def _server_up():
    """Проверить, слушается ли порт модели.

    Returns:
        True, если соединение с 127.0.0.1:11434 устанавливается.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.3)
        return sock.connect_ex((HOST, PORT)) == 0


def _wait_port(up, proc, timeout):
    """Подождать, пока порт придёт в нужное состояние.

    Args:
        up: True, если порт должен открыться.
        proc: Запущенный процесс. None, если его нет.
            Если процесс уже завершился, ждать открытия порта
            дальше не нужно.
        timeout: Сколько секунд ждать.

    Returns:
        True, если состояние порта совпало с up.
    """
    deadline = time.time() + timeout
    while time.time() < deadline:
        if _server_up() == up:
            return True
        if proc is not None and proc.poll() is not None:
            return False
        time.sleep(0.25)
    return _server_up() == up


def _kernel32():
    """Вернуть kernel32 с типами аргументов для 64-битных HANDLE.

    Returns:
        Загруженная библиотека kernel32.
    """
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p]
    kernel32.CreateJobObjectW.restype = ctypes.c_void_p
    kernel32.SetInformationJobObject.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_uint32,
    ]
    kernel32.SetInformationJobObject.restype = wintypes.BOOL
    kernel32.AssignProcessToJobObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
    kernel32.OpenProcess.argtypes = [ctypes.c_uint32, wintypes.BOOL, ctypes.c_uint32]
    kernel32.OpenProcess.restype = ctypes.c_void_p
    kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
    kernel32.CloseHandle.restype = wintypes.BOOL
    return kernel32


def _create_job():
    """Создать задание Windows, которое гасит процессы при закрытии.

    Returns:
        HANDLE задания или None, если создать его не удалось.

    Notes:
        HANDLE не закрывается: он должен жить до выхода процесса
        демо. Тогда Windows завершит процессы внутри задания.
    """

    class _Basic(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", ctypes.c_uint32),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", ctypes.c_uint32),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", ctypes.c_uint32),
            ("SchedulingClass", ctypes.c_uint32),
        ]

    class _Io(ctypes.Structure):
        _fields_ = [
            ("ReadOperationCount", ctypes.c_uint64),
            ("WriteOperationCount", ctypes.c_uint64),
            ("OtherOperationCount", ctypes.c_uint64),
            ("ReadTransferCount", ctypes.c_uint64),
            ("WriteTransferCount", ctypes.c_uint64),
            ("OtherTransferCount", ctypes.c_uint64),
        ]

    class _Extended(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _Basic),
            ("IoInfo", _Io),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    kernel32 = _kernel32()
    job = kernel32.CreateJobObjectW(None, None)
    if not job:
        return None
    info = _Extended()
    info.BasicLimitInformation.LimitFlags = _KILL_ON_JOB_CLOSE
    ok = kernel32.SetInformationJobObject(
        job,
        _JOB_EXTENDED_LIMIT,
        ctypes.byref(info),
        ctypes.sizeof(info),
    )
    if not ok:
        kernel32.CloseHandle(job)
        return None
    return job


def _assign_handle(handle):
    """Поместить процесс в задание демо.

    Args:
        handle: HANDLE процесса Windows.

    Returns:
        True, если процесс привязан к заданию.
    """
    job = _STATE["job"]
    if not job or not handle:
        return False
    return bool(_kernel32().AssignProcessToJobObject(job, handle))


def _adopt_listener():
    """Привязать уже слушающий сервер к процессу демо.

    Returns:
        True, если процесс на порту 11434 помещён в задание.
    """
    pid = _listen_pid()
    if pid is None:
        return False
    access = _PROCESS_SET_QUOTA | _PROCESS_TERMINATE
    kernel32 = _kernel32()
    handle = kernel32.OpenProcess(access, False, pid)
    if not handle:
        return False
    try:
        return _assign_handle(handle)
    finally:
        kernel32.CloseHandle(handle)


def _listen_pid():
    """Найти PID процесса, который слушает порт модели.

    Returns:
        PID или None, если слушателя нет.
    """
    result = subprocess.run(
        ["netstat", "-ano", "-p", "tcp"],
        capture_output=True,
        text=True,
        encoding="oem",
        errors="replace",
        creationflags=_CREATE_NO_WINDOW,
    )
    for line in result.stdout.splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        state = parts[3].upper()
        if parts[1].endswith(f":{PORT}") and state in {"LISTENING", "ПРОСЛУШИВАНИЕ"}:
            try:
                return int(parts[4])
            except ValueError:
                return None
    return None


def _install_ctrl_handler():
    """Остановить модель при закрытии консоли демо.

    Notes:
        Ссылка на обработчик хранится в состоянии модуля, иначе
        сборщик мусора снимет её и Windows перестанет вызывать
        обработчик.
    """

    def _on_ctrl(ctrl_type):
        if ctrl_type in (0, 1, 2, 5, 6):
            stop_model()
        return False

    routine = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.DWORD)
    handler = routine(_on_ctrl)
    _STATE["handler"] = handler
    kernel32 = _kernel32()
    kernel32.SetConsoleCtrlHandler.argtypes = [routine, wintypes.BOOL]
    kernel32.SetConsoleCtrlHandler.restype = wintypes.BOOL
    kernel32.SetConsoleCtrlHandler(handler, True)
