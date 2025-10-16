import coloredlogs, logging
import logging
import time
from typing import Optional
import tqdm

class TqdmLoggingHandler(logging.Handler):
    def __init__(self, level=logging.NOTSET):
        super().__init__(level)

    def emit(self, record):
        try:
            msg = self.format(record)
            tqdm.tqdm.write(msg)
            self.flush()
        except Exception:
            self.handleError(record)

def create_logger(log_name='default'):
    # Added: Create logger and assign handler
    logger = logging.getLogger(log_name)
    color_log(logger)
    #logger.addHandler(TqdmLoggingHandler())
    return logger

def color_log(logger):
    coloredlogs.install(level='DEBUG')
    coloredlogs.install(level='DEBUG', logger=logger)
    coloredlogs.install(fmt='%(asctime)s,%(msecs)03d %(hostname)s %(name)s[%(process)d] %(levelname)s %(message)s')

text_colors = {
    'logs': '\033[34m',  # 033 is the escape code and 34 is the color code
    'info': '\033[32m',
    'warning': '\033[33m',
    'error': '\033[31m',
    'bold': '\033[1m',
    'end_color': '\033[0m',
    'light_red': '\033[36m'
}

def get_curr_time_stamp() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")

def error(message: str) -> None:
    time_stamp = get_curr_time_stamp()
    error_str = text_colors['error'] + text_colors['bold'] + 'ERROR  ' + text_colors['end_color']
    print('{} - {} - {}'.format(time_stamp, error_str, message))
    print('{} - {} - {}'.format(time_stamp, error_str, 'Exiting!!!'))
    exit(-1)

def color_text(in_text: str) -> str:
    return text_colors['light_red'] + in_text + text_colors['end_color']

def log(message: str) -> None:
    time_stamp = get_curr_time_stamp()
    log_str = text_colors['logs'] + text_colors['bold'] + 'LOGS   ' + text_colors['end_color']
    print('{} - {} - {}'.format(time_stamp, log_str, message))

def warning(message: str) -> None:
    time_stamp = get_curr_time_stamp()
    warn_str = text_colors['warning'] + text_colors['bold'] + 'WARNING' + text_colors['end_color']
    print('{} - {} - {}'.format(time_stamp, warn_str, message))

def info(message: str, print_line: Optional[bool] = False) -> None:
    time_stamp = get_curr_time_stamp()
    info_str = text_colors['info'] + text_colors['bold'] + 'INFO   ' + text_colors['end_color']
    print('{} - {} - {}'.format(time_stamp, info_str, message))
    if print_line:
        double_dash_line(dashes=150)

def double_dash_line(dashes: Optional[int] = 75) -> None:
    strok = text_colors['error'] + '=' * dashes + text_colors['end_color']
    return strok

def singe_dash_line(dashes: Optional[int] = 67) -> None:
    print('-' * dashes)

def print_header(header: str) -> None:
    double_dash_line()
    print(text_colors['info'] + text_colors['bold'] + '=' * 50 + str(header) + text_colors['end_color'])
    double_dash_line()

def print_header_minor(header: str) -> None:
    print(text_colors['warning'] + text_colors['bold'] + '=' * 25 + str(header) + text_colors['end_color'])
