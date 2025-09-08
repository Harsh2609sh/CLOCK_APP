import matplotlib.pyplot as plt
import numpy as np
import matplotlib.animation as animation
from datetime import datetime
import pytz
import random
from matplotlib.patches import Circle

# -----------------------------
# CLOCK CONFIGURATION
# -----------------------------
ROWS, COLS           = 6, 4
CELLS                = ROWS * COLS      # 24 dials per digit
DIGITS               = 4                # H1, H2, M1, M2
TOTAL_DIALS          = CELLS * DIGITS   # 96 dials
HAND_SCALE           = 0.48
GRID_GAP, MATRIX_GAP = 0.1, 2
CLOCK_INTERVAL_MS    = 50               # ~20 FPS for clock
CW_SPEED             = 1.5              # Reduced for slower overall motion
CCW_SPEED            = 1.5              # Reduced for slower overall motion
# 15-second full cycle
CYCLE_FRAMES         = int(15_000 / CLOCK_INTERVAL_MS)   # 300 frames
# build each digit over 1 s
BUILD_FRAMES         = int(1_000 / CLOCK_INTERVAL_MS)    # ~20 frames
# Start building all digits at the beginning of the cycle
FREEZE_AT            = [0, BUILD_FRAMES, BUILD_FRAMES*2, BUILD_FRAMES*3]  # Start at 0, 20, 40, 60 frames
# hold the static HH:MM for 3 s
HOLD_FRAMES          = int(3_000 / CLOCK_INTERVAL_MS)    # ~60 frames
# Hold period starts after all digits are built
HOLD_START           = BUILD_FRAMES * DIGITS        # When all digits are built (80 frames)
HOLD_END             = HOLD_START + HOLD_FRAMES      # After 3 seconds of holding
# Preparation phase frames
PREP_FRAMES          = 30  # Increased for smoother transition

# -----------------------------
# STAR ANIMATION CONFIGURATION
# -----------------------------
NUM_STARS = 15          # stars active at once
STAR_INTERVAL_MS = 200  # ms between frames for stars
STAR_SIZE = 110         # maximum star size (larger because star marker is smaller)
STAR_LIFETIME = 20      # frames for fade-in + fade-out
MIN_STAR_DIST = 0.4     # minimum distance between stars

# -----------------------------
# EASING FUNCTIONS
# -----------------------------
def ease_out_quad(t):
    return 1 - (1 - t)*(1 - t)

def ease_in_out_cubic(t):
    if t < 0.5:
        return 4 * t * t * t
    else:
        return 1 - pow(-2 * t + 2, 3) / 2

def ease_out_sine(t):
    return np.sin(t * np.pi / 2)

def ease_in_sine(t):
    return 1 - np.cos(t * np.pi / 2)

def ease_in_out_sine(t):
    return -(np.cos(np.pi * t) - 1) / 2

# -----------------------------
# DIGIT PATTERNS (24 tuples each)
# -----------------------------
zero_pattern = [
    ( 90,180),(270, 90),(270, 90),(180,270),
    (  0,180),( 90,180),(270,180),(  0,180),
    (  0,180),(  0,180),(  0,180),(  0,180),
    (  0,180),(  0,180),(  0,180),(  0,180),
    (  0,180),(  0, 90),(  0,270),(  0,180),
    (  0, 90),(270, 90),(270, 90),(270,  0)
]

one_pattern = [
    ( 90,180),( 90,270),(270,180),(240,240),
    (  0, 90),(270,180),(  0,180),(240,240),
    (240,240),(  0,180),(  0,180),(240,240),
    (240,240),(  0,180),(  0,180),(240,240),
    (  0,180),(  0,270),(  0, 90),(270,180),
    (  0, 90),(270, 90),(270, 90),(  0,270)
]

two_pattern = [
    ( 90,180),( 90,270),(90,270),(270,180),
    (  0,90),(270, 90),(270,180),( 00,180),
    ( 90,180),(270, 90),(270,000),(000,180),
    ( 00,180),(240,240),(90.,180),( 00,270),
    (180,00),(240,240),(000,90),(270,180),
    ( 90,0),(270, 90),(270, 90),(270,000)
]

three_pattern = [
    ( 90,180),( 90,270),(90,270),(270,180),
    (  0,90),(270, 90),(270,180),(  0,180),
    (90,180),(90,270),( 0,270),(  0,180),
    (0,90),(270,90),(270,180),(0,180),
    (180,90),(90,270),(  0,270),(  0,180),
    (  0, 90),(270, 90),(270, 90),(  0,270)
]

four_pattern = [
    (90, 180), (270,180),(180,90),(270,180), 
    (0,180), (0,180),(0,180),(0,180), 
    (0,180), (0,90),(0,270),(0,180),      
    (0,90),(270,90),(270,180),(0,180),
    (240,240), (240,240),(0,180),(0,180),
    (240,240), (240,240),(0,90),(0,270)
]

five_pattern = [
    ( 90,180),( 90,270),(270,90),(270,180),
    (  0,180),( 90,180),(270, 90),(  0,270),
    (  0,180),(  0, 90),(270, 90),(270,180),
    (  0, 90),(270, 90),(270,180),(  0,180),
    ( 90,180),(270, 90),(  0,270),(  0,180),
    (  0, 90),(270, 90),(270, 90),(  0,270)
]

six_pattern = [
    ( 90,180),( 90,270),(90,270),(270,180),
    (180,00),(180, 90),(270, 90),(  0,270),
    (00,180),(00,180),(240,240),( 240,240),
    (180, 00), (000, 90),(270, 90),(270,180),
    (180,00),(90, 90),(270,270),(  0,180),
    (  0, 90),(270, 90),(270, 90),(  0,270)
]

seven_pattern = [
    ( 90,180),( 90,270),( 90,270),(270,180),
    (  0, 90),( 90,270),(270,180),(  0,180),
    (240,240),(240,240),(  0,180),(000,180),
    (240,240),(240,240),(  0,180),(000,180),
    (240,240),(240,240),(  0,180),(  0,180),
    (240,240),(240,240),(000, 90),(  0,270)
]

eight_pattern = [
    ( 90,180),( 90,270),(90,270),(270,180),
    (  0,180),( 90,180),(270,180),(  0,180),
    (  0,150),(  0, 90),(270,   0),(  0,210),
    ( 30,180),( 90,180),(270,180),(325,180),
    (  0,180),(  0, 90),(  0,270),(  0,180),
    (  0, 90),(270, 90),(270, 90),(  0,270)
]

nine_pattern = [
    ( 90,180),( 90,270),(90,270),(270,180),
    (180,00),( 90, 90),(270,270),(  0,180),
    (90,000),(90,270),(270,180),(   0,180),
    (240,240), (240,240),(000,180),(0,180),
    (180,90),(90,270),(  0,270),(  0,180),
    (  0, 90),(270, 90),(270, 90),(  0,270)
]

DIGIT_PATTERNS = {
    0: zero_pattern,
    1: one_pattern,
    2: two_pattern,
    3: three_pattern,
    4: four_pattern,
    5: five_pattern,
    6: six_pattern,
    7: seven_pattern,
    8: eight_pattern,
    9: nine_pattern
}

# -----------------------------
# IST → 12-HOUR DIGITS HELPER
# -----------------------------
def get_ist_digits():
    utc = pytz.utc.localize(datetime.utcnow())
    ist = utc.astimezone(pytz.timezone('Asia/Kolkata'))
    h, m = ist.hour, ist.minute
    # convert to 12-h, with 12 instead of 0
    h12 = h % 12
    if h12 == 0:
        h12 = 12
    return [h12 // 10, h12 % 10, m // 10, m % 10]

# -----------------------------
# CLOCK HELPER FUNCTIONS
# -----------------------------
def slerp_angle(start, end, t):
    """Spherically linear interpolate between two angles, taking the shortest path."""
    diff = (end - start + 180) % 360 - 180
    return start + diff * t

def get_sync_offset(dial_index, total_dials, frame, total_frames):
    """Calculate a dynamic synchronization offset that creates a wave effect."""
    # Create a traveling wave pattern
    wave_position = (frame / total_frames) * 2 * np.pi
    dial_phase = (dial_index / total_dials) * 2 * np.pi
    return np.sin(wave_position + dial_phase) * 5  # Reduced to ±5 degrees for smoother motion

# -----------------------------
# STAR ANIMATION HELPERS
# -----------------------------
def generate_star_position(existing_positions):
    max_attempts = 50
    for _ in range(max_attempts):
        x = np.random.uniform(-1, 1)
        y = np.random.uniform(-1, 1)
        if all(np.hypot(x - ex, y - ey) > MIN_STAR_DIST for ex, ey in existing_positions):
            return x, y
    return np.random.uniform(-1, 1), np.random.uniform(-1, 1)

class Star:
    def __init__(self, existing_positions):
        self.reset(existing_positions)
    
    def reset(self, existing_positions):
        self.x, self.y = generate_star_position(existing_positions)
        self.size = np.random.uniform(40, STAR_SIZE)  # bigger for star markers
        self.age = 0
        self.lifetime = STAR_LIFETIME
    
    def update(self, existing_positions):
        self.age += 1
        if self.age >= self.lifetime:
            self.reset(existing_positions)
    
    def alpha(self):
        half = self.lifetime // 2
        if self.age < half:
            return self.age / half
        else:
            return 1 - (self.age - half) / half

# -----------------------------
# SET UP FIGURE & AXES
# -----------------------------
fig = plt.figure(figsize=(8, 12), facecolor="black")

# Create star background axes (covers entire figure)
star_ax = fig.add_axes([0, 0, 1, 1], zorder=-1)
star_ax.set_xlim(-1, 1)
star_ax.set_ylim(-1, 1)
star_ax.axis("off")
star_ax.set_facecolor("black")

# Create clock axes (on top of stars)
clock_ax = fig.add_axes([0, 0, 1, 1], zorder=0)
clock_ax.set_aspect('equal')
clock_ax.axis('off')
clock_ax.set_facecolor('none')  # Transparent background

# -----------------------------
# INITIALIZE STARS
# -----------------------------
stars = []
star_positions = []
for _ in range(NUM_STARS):
    star = Star(star_positions)
    stars.append(star)
    star_positions.append((star.x, star.y))

# -----------------------------
# INITIALIZE CLOCK DIALS
# -----------------------------
dials = []
for block in range(DIGITS):
    row_off, col_off = divmod(block, 2)
    ox = col_off * (COLS*(2*HAND_SCALE + GRID_GAP) + MATRIX_GAP)
    oy = row_off * (ROWS*(2*HAND_SCALE + GRID_GAP) + MATRIX_GAP)
    for i in range(CELLS):
        r, c = divmod(i, COLS)
        cx = ox + c*(2*HAND_SCALE + GRID_GAP)
        cy = -oy - r*(2*HAND_SCALE + GRID_GAP)
        
        # Create a shadow circle for 3D effect (slightly offset and darker)
        shadow_offset = 0.03  # Small offset for subtle 3D effect
        shadow_radius = HAND_SCALE * 1.1  # Same size as the dial circle
        shadow = Circle((cx + shadow_offset, cy - shadow_offset), shadow_radius, fill=False, 
                      edgecolor='#2a2a2a', linewidth=0.8, alpha=0.5)  # Dark gray shadow
        clock_ax.add_patch(shadow)
        
        # Create a subtle circle for the dial (clock face) with slate gray
        circle_radius = HAND_SCALE * 1.1  # Slightly larger than hand length
        circle = Circle((cx, cy), circle_radius, fill=False, 
                      edgecolor='#708090', linewidth=0.8, alpha=0.7)  # Slate gray color
        clock_ax.add_patch(circle)
        
        # Create hands with turquoise blue color
        h1, = clock_ax.plot([cx, cx], [cy, cy + HAND_SCALE], color='#40E0D0', lw=1.5)  # Turquoise blue
        h2, = clock_ax.plot([cx, cx], [cy, cy + HAND_SCALE], color='#40E0D0', lw=1.5)  # Turquoise blue
        
        # Add a small center dot for each dial with a more prominent lavender
        center_dot, = clock_ax.plot([cx], [cy], 'o', color='#E6E6FA', markersize=3)  # Light lavender (more visible)
        
        # Assign random starting angles for each hand
        start_angle1 = random.uniform(0, 360)
        start_angle2 = random.uniform(0, 360)
        
        dials.append({
            'block'       : block,
            'cx'          : cx,
            'cy'          : cy,
            'hand1'       : h1,
            'hand2'       : h2,
            'circle'      : circle,  # Store the circle reference
            'center_dot'  : center_dot,  # Store the center dot reference
            'shadow'      : shadow,   # Store the shadow reference
            'angle1'      : start_angle1,
            'angle2'      : start_angle2,
            'start_angle1': start_angle1,
            'start_angle2': start_angle2,
            'build_start1': None,
            'build_start2': None,
            'prep_start1' : None,
            'prep_start2' : None,
            'index'       : len(dials),  # Store index for synchronization
            'last_angle1' : start_angle1,  # Track last angle for continuous motion
            'last_angle2' : start_angle2,  # Track last angle for continuous motion
            'spin_phase'  : True,          # Track if we're in spin phase
            'last_cycle_frame': 0         # Track the last cycle frame
        })

current_digits = [0, 0, 0, 0]

# -----------------------------
# ANIMATION FUNCTIONS
# -----------------------------
def update_stars():
    star_ax.clear()
    star_ax.set_xlim(-1, 1)
    star_ax.set_ylim(-1, 1)
    star_ax.axis("off")
    star_ax.set_facecolor("black")
    
    positions = []
    for star in stars:
        star.update(positions)
        positions.append((star.x, star.y))
        star_ax.scatter(
            star.x, star.y,
            s=star.size,
            c="white",
            alpha=star.alpha(),
            marker="*",       # ✨ star shape instead of circle
            edgecolors="none"
        )

def update_clock(frame):
    f = frame % CYCLE_FRAMES
    
    # Only update digits at the beginning of each cycle without resetting state
    if f == 0:
        current_digits[:] = get_ist_digits()
        # Don't reset any state to maintain continuity
    
    # which blocks have finished their 1 s build?
    frozen = [b for b in range(DIGITS)
              if f >= FREEZE_AT[b] + BUILD_FRAMES]
    
    for idx, d in enumerate(dials):
        blk = d['block']
        pos = idx % CELLS
        tgt1, tgt2 = DIGIT_PATTERNS[current_digits[blk]][pos]
        start = FREEZE_AT[blk]
        end   = start + BUILD_FRAMES
        
        # Preparation phase - PREP_FRAMES before building starts
        prep_start = start - PREP_FRAMES
        prep_end = start
        
        # Get dynamic synchronization offset for this dial
        sync_offset = get_sync_offset(d['index'], TOTAL_DIALS, f, CYCLE_FRAMES)
        
        # snapshot spinner at preparation start
        if f == prep_start:
            d['prep_start1'] = d['last_angle1']
            d['prep_start2'] = d['last_angle2']
            d['spin_phase'] = False
        
        # snapshot spinner at build start
        if f == start:
            d['build_start1'] = d['last_angle1']
            d['build_start2'] = d['last_angle2']
        
        # during the preparation phase?
        if prep_start <= f < prep_end:
            # If prep_start values are None, set them
            if d['prep_start1'] is None:
                d['prep_start1'] = d['last_angle1']
            if d['prep_start2'] is None:
                d['prep_start2'] = d['last_angle2']
                
            t = (f - prep_start) / (prep_end - prep_start)
            # Use a smooth easing function for preparation
            alpha = ease_in_out_sine(t)
            
            # Calculate target angles with minimal synchronization offset
            prep_tgt1 = (tgt1 + sync_offset * 0.2) % 360
            prep_tgt2 = (tgt2 - sync_offset * 0.2) % 360
            
            # NEW APPROACH: Gradually slow down and align to target
            # First, calculate the current spin position with decreasing speed
            spin_factor = 1 - alpha  # Gradually reduce spin speed
            current_spin1 = (d['prep_start1'] + (f - prep_start) * CW_SPEED * spin_factor) % 360
            current_spin2 = (d['prep_start2'] - (f - prep_start) * CCW_SPEED * spin_factor) % 360
            
            # Then blend between the slowed spin and the target
            a1 = slerp_angle(current_spin1, prep_tgt1, alpha)
            a2 = slerp_angle(current_spin2, prep_tgt2, alpha)
        
        # during the 1 s build window?
        elif start <= f < end:
            # If build_start values are None, set them
            if d['build_start1'] is None:
                d['build_start1'] = d['last_angle1']
            if d['build_start2'] is None:
                d['build_start2'] = d['last_angle2']
                
            t = (f - start) / BUILD_FRAMES
            # Use cubic easing for more professional animation
            alpha = ease_in_out_cubic(t)
            
            # Apply minimal synchronization offset during build
            build_tgt1 = (tgt1 + sync_offset * (1 - alpha) * 0.2) % 360
            build_tgt2 = (tgt2 - sync_offset * (1 - alpha) * 0.2) % 360
            
            # Use the slerp function for smooth, shortest-path rotation
            a1 = slerp_angle(d['build_start1'], build_tgt1, alpha)
            a2 = slerp_angle(d['build_start2'], build_tgt2, alpha)
        
        # during the hold period?
        elif HOLD_START <= f < HOLD_END:
            # Keep the digits static
            a1, a2 = tgt1, tgt2
            d['spin_phase'] = False
        
        # fully built & holding?
        elif blk in frozen and f < HOLD_START:
            a1, a2 = tgt1, tgt2
        
        # otherwise spinning freely
        else:
            if d['spin_phase']:
                # Continue spinning from the last angle
                a1 = (d['last_angle1'] + CW_SPEED) % 360
                a2 = (d['last_angle2'] - CCW_SPEED) % 360
            else:
                # First frame after hold - start spinning from the hold position
                a1 = (tgt1 + CW_SPEED) % 360
                a2 = (tgt2 - CCW_SPEED) % 360
                d['spin_phase'] = True
        
        d['last_angle1'], d['last_angle2'] = a1, a2
        d['angle1'], d['angle2'] = a1, a2
        
        # draw hand1 (CW)
        x1 = d['cx'] + HAND_SCALE * np.sin(np.radians(a1))
        y1 = d['cy'] + HAND_SCALE * np.cos(np.radians(a1))
        d['hand1'].set_data([d['cx'], x1], [d['cy'], y1])
        
        # draw hand2 (CCW)
        x2 = d['cx'] + HAND_SCALE * np.sin(np.radians(a2))
        y2 = d['cy'] + HAND_SCALE * np.cos(np.radians(a2))
        d['hand2'].set_data([d['cx'], x2], [d['cy'], y2])

# -----------------------------
# COMBINED ANIMATION UPDATE
# -----------------------------
def combined_update(frame):
    # Update stars every 4 frames (200ms interval)
    if frame % 4 == 0:
        update_stars()
    
    # Update clock every frame (50ms interval)
    update_clock(frame)

# Create animation with clock's interval (50ms)
ani = animation.FuncAnimation(
    fig, combined_update,
    interval=CLOCK_INTERVAL_MS,
    blit=False  # Disable blitting to avoid errors
)

plt.show()