import matplotlib.pyplot as plt
import matplotlib.animation as animation
import matplotlib.patches as patches
import numpy as np

def animate_mass_spring_damper(t, x, save_path=None):
    """
    Animates a mass-spring-damper system.
    
    Parameters:
    t: array-like, time vector
    x: array-like, position vector of the mass
    save_path: str, optional path to save the animation (e.g., 'animation.mp4', 'animation.gif')
    """
    fig, ax = plt.subplots(figsize=(10, 4))
    
    min_x = np.min(x)
    max_x = np.max(x)
    
    mass_width = 1.0
    mass_height = 1.0
    
    # Fixed wall is placed to the left of the minimum position
    wall_x = min(-1.0, min_x - mass_width - 1.0)
    
    # Setup the plot limits
    ax.set_xlim(wall_x - 0.5, max_x + mass_width + 1.0)
    ax.set_ylim(-1.0, 2.0)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    ax.set_title('Mass-Spring-Damper System')
    ax.set_xlabel('Position (x)')
    
    # Hide y ticks
    ax.set_yticks([])
    
    # Wall (left)
    ax.plot([wall_x, wall_x], [-0.5, 1.5], 'k-', lw=4)
    # Floor (bottom)
    ax.plot([wall_x, max_x + mass_width + 1.0], [-0.5, -0.5], 'k-', lw=2)
    # Add hatching to wall and floor
    for i in range(10):
        y_hatch = -0.5 + i * 0.2
        if y_hatch <= 1.5:
            ax.plot([wall_x - 0.2, wall_x], [y_hatch - 0.2, y_hatch], 'k-', lw=1)
    for i in np.arange(wall_x, max_x + mass_width + 1.0, 0.4):
        ax.plot([i, i - 0.2], [-0.5, -0.7], 'k-', lw=1)

    # Mass
    mass = patches.Rectangle((x[0] - mass_width/2, -0.5), mass_width, mass_height, 
                             linewidth=2, edgecolor='black', facecolor='dodgerblue', zorder=3)
    ax.add_patch(mass)
    
    # Elements for Spring (top) and Damper (bottom)
    spring_y = 0.6
    damper_y = 0.0
    
    spring_line, = ax.plot([], [], 'k-', lw=1.5)
    
    # Damper elements
    # Cylinder attached to wall
    cyl_length = 0.8
    cyl_height = 0.3
    damper_cyl_t, = ax.plot([], [], 'k-', lw=2)
    damper_cyl_b, = ax.plot([], [], 'k-', lw=2)
    damper_cyl_l, = ax.plot([], [], 'k-', lw=2)
    damper_rod_wall, = ax.plot([], [], 'k-', lw=2)
    
    # Piston attached to mass
    damper_piston, = ax.plot([], [], 'k-', lw=2)
    damper_rod_mass, = ax.plot([], [], 'k-', lw=2)
    
    def generate_spring_coords(start_x, end_x, y_pos, coils=8, width=0.3):
        # Generate points for a zigzag spring
        x_coords = np.zeros(coils * 2 + 4)
        y_coords = np.ones_like(x_coords) * y_pos
        
        # Flat ends
        flat_len = 0.2
        x_coords[0] = start_x
        x_coords[1] = start_x + flat_len
        x_coords[-2] = end_x - flat_len
        x_coords[-1] = end_x
        
        # Zigzag part
        spring_x = np.linspace(start_x + flat_len, end_x - flat_len, coils * 2 + 2)
        x_coords[1:-1] = spring_x
        
        y_coords[2:-2:2] = y_pos + width / 2
        y_coords[3:-2:2] = y_pos - width / 2
        
        return x_coords, y_coords

    def init():
        return update(0)

    def update(frame):
        current_x = x[frame]
        mass_left_edge = current_x - mass_width/2
        mass.set_xy((mass_left_edge, -0.5))
        
        # Spring update
        sx, sy = generate_spring_coords(wall_x, mass_left_edge, spring_y)
        spring_line.set_data(sx, sy)
        
        # Damper update
        # Cylinder length is fixed, but let's make it proportional to resting length or just fixed
        # Cylinder attached to wall
        rod_w_end = wall_x + 0.4
        damper_rod_wall.set_data([wall_x, rod_w_end], [damper_y, damper_y])
        damper_cyl_l.set_data([rod_w_end, rod_w_end], [damper_y - cyl_height/2, damper_y + cyl_height/2])
        damper_cyl_t.set_data([rod_w_end, rod_w_end + cyl_length], [damper_y + cyl_height/2, damper_y + cyl_height/2])
        damper_cyl_b.set_data([rod_w_end, rod_w_end + cyl_length], [damper_y - cyl_height/2, damper_y - cyl_height/2])
        
        # Piston attached to mass
        piston_x = min(mass_left_edge - 0.2, rod_w_end + cyl_length - 0.1)
        damper_rod_mass.set_data([piston_x, mass_left_edge], [damper_y, damper_y])
        damper_piston.set_data([piston_x, piston_x], [damper_y - cyl_height/2 + 0.05, damper_y + cyl_height/2 - 0.05])
        
        return (mass, spring_line, damper_rod_wall, damper_cyl_l, damper_cyl_t, damper_cyl_b, damper_rod_mass, damper_piston)

    # Calculate dt for the interval. Ensure it's in milliseconds
    dt = t[1] - t[0] if len(t) > 1 else 0.1
    interval = max(10, int(dt * 1000))
    
    ani = animation.FuncAnimation(fig, update, frames=len(t),
                                  init_func=init, blit=True, interval=interval)
    
    if save_path:
        # Assuming we want to save
        ani.save(save_path, writer='pillow' if save_path.endswith('.gif') else 'ffmpeg')
        
    plt.tight_layout()
    return ani

def plot_mass_spring_damper(x_pos):
    """
    Plots a static mass-spring-damper system at a given position.
    
    Parameters:
    x_pos: float, position of the mass
    """
    animate_mass_spring_damper([0], [x_pos])
