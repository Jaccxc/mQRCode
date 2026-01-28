from rich.console import Console
from rich.text import Text

import numpy as np
import qrcode as qr
import math
import sys
import io

# 解決 Windows 終端機編碼問題
if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

console = Console()
np.set_printoptions(threshold=np.inf)

TL_STAIRCASE_CORNER_SHAPE = np.array([[0, 1], [1, 1]])
TR_STAIRCASE_CORNER_SHAPE = np.rot90(TL_STAIRCASE_CORNER_SHAPE, k=3)
DL_STAIRCASE_CORNER_SHAPE = np.rot90(TL_STAIRCASE_CORNER_SHAPE, k=1)
DR_STAIRCASE_CORNER_SHAPE = np.rot90(TL_STAIRCASE_CORNER_SHAPE, k=2)

L_STAIRCASE_SIDE_SHAPE = np.array([[0, 1], [0, 1]])
R_STAIRCASE_SIDE_SHAPE = np.rot90(L_STAIRCASE_SIDE_SHAPE, k=2)
U_STAIRCASE_SIDE_SHAPE = np.rot90(L_STAIRCASE_SIDE_SHAPE, k=3)
D_STAIRCASE_SIDE_SHAPE = np.rot90(L_STAIRCASE_SIDE_SHAPE, k=1)

TL_STAIRCASE_CORNER_THIN_SHAPE = np.array([[0, 0], [0, 1]])
TR_STAIRCASE_CORNER_THIN_SHAPE = np.rot90(TL_STAIRCASE_CORNER_THIN_SHAPE, k=3)
DL_STAIRCASE_CORNER_THIN_SHAPE = np.rot90(TL_STAIRCASE_CORNER_THIN_SHAPE, k=1)
DR_STAIRCASE_CORNER_THIN_SHAPE = np.rot90(TL_STAIRCASE_CORNER_THIN_SHAPE, k=2)

BLOCK_SHAPE = np.array([[1, 1], [1, 1]])
SLAB_SHAPE = np.array([[0, 0], [0, 0]])

BLOCK_SIDE_LENGTH = 2

AVAILABLE_SHAPES = [
    TL_STAIRCASE_CORNER_SHAPE,
    TR_STAIRCASE_CORNER_SHAPE,
    DL_STAIRCASE_CORNER_SHAPE,
    DR_STAIRCASE_CORNER_SHAPE,
    L_STAIRCASE_SIDE_SHAPE,
    R_STAIRCASE_SIDE_SHAPE,
    U_STAIRCASE_SIDE_SHAPE,
    D_STAIRCASE_SIDE_SHAPE,
    TL_STAIRCASE_CORNER_THIN_SHAPE,
    TR_STAIRCASE_CORNER_THIN_SHAPE,
    DL_STAIRCASE_CORNER_THIN_SHAPE,
    DR_STAIRCASE_CORNER_THIN_SHAPE,
    BLOCK_SHAPE,
    SLAB_SHAPE
]

BLOCK_COLORS = [
    "red",
    "orange",
    "yellow",
    "green",
    "cyan",
    "blue",
    "magenta",
    "green",
    "white",
    "bright_black",
    "green",
    "green",
    "green",
    "green",
]

class ColoredBlock:
    def __init__(self, shape: np.ndarray | None, color: str):
        self.shape = shape
        self.color = color

AVAILABLE_BLOCKS = [
    ColoredBlock(TL_STAIRCASE_CORNER_SHAPE, "green"),
    ColoredBlock(TR_STAIRCASE_CORNER_SHAPE, "green"),
    ColoredBlock(DL_STAIRCASE_CORNER_SHAPE, "green"),
    ColoredBlock(DR_STAIRCASE_CORNER_SHAPE, "green"),
    ColoredBlock(L_STAIRCASE_SIDE_SHAPE, "green"),
    ColoredBlock(R_STAIRCASE_SIDE_SHAPE, "green"),
    ColoredBlock(U_STAIRCASE_SIDE_SHAPE, "green"),
    ColoredBlock(D_STAIRCASE_SIDE_SHAPE, "green"),
    ColoredBlock(TL_STAIRCASE_CORNER_THIN_SHAPE, "green"),
    ColoredBlock(TR_STAIRCASE_CORNER_THIN_SHAPE, "green"),
    ColoredBlock(DL_STAIRCASE_CORNER_THIN_SHAPE, "green"),
    ColoredBlock(DR_STAIRCASE_CORNER_THIN_SHAPE, "green"),
    ColoredBlock(BLOCK_SHAPE, "green"),
    ColoredBlock(SLAB_SHAPE, "green"),
]

class BlockGrid:
    pass

def make_qr_matrix(data: str, size_multiple: int = 4):
    qr_instance = qr.QRCode(
        version=None,
        error_correction=qr.constants.ERROR_CORRECT_M,
        box_size=1,
        border=0
    )

    PADDING_BORDER = 3

    qr_instance.add_data(data)
    qr_instance.make(fit=True)

    core = np.array(qr_instance.get_matrix(), dtype=np.uint8)
    n = core.shape[0]

    target = math.ceil(n / size_multiple) * size_multiple
    pad_total = target - n
    pad = pad_total // 2 + PADDING_BORDER

    padded = np.pad(
        core,
        pad_width=((pad-1, pad), (pad-1, pad)),
        mode="constant",
        constant_values=0
    )

    return padded, pad

class PlacedBlock:
    def __init__(self, template: ColoredBlock, error_mask: np.ndarray):
        self.template = template
        self.error_mask = error_mask
        self.total_errors = np.sum(error_mask)

def find_best_match(block_slice: np.ndarray, available_blocks: list[ColoredBlock]) -> PlacedBlock:
    best_template = None
    min_errors = BLOCK_SIDE_LENGTH * BLOCK_SIDE_LENGTH + 1
    best_error_mask = None

    for template in available_blocks:
        error_mask = (block_slice != template.shape)
        num_errors = np.sum(error_mask)
        
        if num_errors < min_errors:
            min_errors = num_errors
            best_template = template
            best_error_mask = error_mask
            if min_errors == 0:
                break
                
    return PlacedBlock(best_template, best_error_mask)

def fixed_grid_check(qr_code_matrix: np.ndarray, begin_x: int, begin_y: int, end_x: int, end_y: int):
    block_grid = []
    total_errors = 0
    
    for i in range(begin_x, end_x, BLOCK_SIDE_LENGTH):
        row = []
        for j in range(begin_y, end_y, BLOCK_SIDE_LENGTH):
            block_slice = qr_code_matrix[i:i+BLOCK_SIDE_LENGTH, j:j+BLOCK_SIDE_LENGTH]
            
            if block_slice.shape == (BLOCK_SIDE_LENGTH, BLOCK_SIDE_LENGTH):
                placed_block = find_best_match(block_slice, AVAILABLE_BLOCKS)
                row.append(placed_block)
                total_errors += placed_block.total_errors
            else:
                error_mask = np.ones((BLOCK_SIDE_LENGTH, BLOCK_SIDE_LENGTH), dtype=bool)
                row.append(PlacedBlock(AVAILABLE_BLOCKS[-1], error_mask)) 
                total_errors += BLOCK_SIDE_LENGTH * BLOCK_SIDE_LENGTH
        block_grid.append(row)

    return block_grid, total_errors

def render_block_grid(block_grid: list[list[PlacedBlock]], grid_coloring: bool = False, error_coloring: bool = False):
    for i, block_row in enumerate(block_grid):
        is_even_row = i % 2 == 0
        for r in range(BLOCK_SIDE_LENGTH):
            line = Text()
            for j, placed_block in enumerate(block_row):
                is_even_column = j % 2 == 0
                template = placed_block.template
                error_mask = placed_block.error_mask

                grid_color = "green" if (is_even_row and is_even_column) or (not is_even_row and not is_even_column) else "white"
                base_color = grid_color if grid_coloring else "white"
                
                for c in range(BLOCK_SIDE_LENGTH):
                    if error_mask[r, c] and error_coloring:
                        style = "bold red"
                    else:
                        val = template.shape[r, c]
                        if val:
                            style = f"bold {base_color}"
                        else:
                            style = f"dim {base_color}"
                    line.append("██", style=style)
            console.print(line)

def render_qr_matrix(qr_code_matrix: np.ndarray):
    for i in range(len(qr_code_matrix)):
        line = Text()
        for j in range(len(qr_code_matrix[i])):
            if qr_code_matrix[i][j]:
                line.append("██", style=f"bold white")
            else:
                line.append("██", style=f"black")
        console.print(line)

def grid_check(qr_code_matrix: np.ndarray):
    
    qr_code_side_length = qr_code_matrix.shape[0]

    begin_x = 0
    begin_y = 0
    end_x = qr_code_side_length
    end_y = qr_code_side_length

    increments = [
        (0, 0),
        (0, 1),
        (1, 0),
        (1, 1)
    ]

    least_errors = math.inf
    best_block_grid = None

    for i in range(4):
        offset_x, offset_y = increments[i]
        
        current_end_x = end_x - ((end_x - (begin_x + offset_x)) % BLOCK_SIDE_LENGTH)
        current_end_y = end_y - ((end_y - (begin_y + offset_y)) % BLOCK_SIDE_LENGTH)

        block_grid, errors = fixed_grid_check(
            qr_code_matrix, 
            begin_x + offset_x, 
            begin_y + offset_y, 
            current_end_x, 
            current_end_y
        )

        if errors < least_errors:
            least_errors = errors
            best_block_grid = block_grid

        console.print(f"\n[bold yellow]Offset: {increments[i]}, Errors: {errors}[/bold yellow]")
        render_block_grid(block_grid, grid_coloring=True, error_coloring=True)

    return best_block_grid, least_errors


def main():
    matrix, border = make_qr_matrix("https://example.com")

    print(f"QR code matrix:")
    print(f"Border: {border}")
    print(f"Side length: {len(matrix)}")

    best_block_grid, least_errors = grid_check(matrix)

    print(f"Raw QR code matrix:")
    render_qr_matrix(matrix)
    print(f"Best block grid:")
    render_block_grid(best_block_grid)
    print(f"Build instructions:")
    render_block_grid(best_block_grid, grid_coloring=True)
    print(f"Least errors: {least_errors}")



if __name__ == "__main__":
    main()












