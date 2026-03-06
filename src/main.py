import math
import csv
import os
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# -----------------------------
# SETTINGS
# -----------------------------
CAR_POS = (0, 0)
BRAKE_DISTANCE = 2.0
WARNING_DISTANCE = 4.5

pedestrians = {
    "Ped 1": [(8, 8), (7, 7), (6, 6), (5, 5), (4, 4), (3, 3), (2, 2), (1.5, 1.5)],
    "Ped 2": [(7, 1), (7, 1), (7, 1), (7, 1), (7, 1), (7, 1), (7, 1), (7, 1)],
    "Ped 3": [(9, 6), (8.7, 6.2), (8.4, 6.4), (8.1, 6.6), (7.8, 6.8), (7.5, 7.0), (7.2, 7.2), (6.9, 7.4)],
}

# -----------------------------
# PATHS
# -----------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SCREENSHOT_DIR = os.path.join(BASE_DIR, "screenshots")
DOCS_DIR = os.path.join(BASE_DIR, "docs")

os.makedirs(SCREENSHOT_DIR, exist_ok=True)
os.makedirs(DOCS_DIR, exist_ok=True)

CSV_PATH = os.path.join(DOCS_DIR, "simulation_log.csv")
IMG_PATH = os.path.join(SCREENSHOT_DIR, "multi_ped_demo.png")

# -----------------------------
# HELPER FUNCTIONS
# -----------------------------
def distance(a, b):
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)

def predict_intention(old_pos, new_pos, car_pos):
    old_d = distance(old_pos, car_pos)
    new_d = distance(new_pos, car_pos)

    if new_d < old_d:
        return "CROSSING"
    return "NOT CROSSING"

def clamp(value, low=0.0, high=1.0):
    return max(low, min(high, value))

def calculate_risk(label, dist):
    if label == "UNKNOWN":
        return 0.05
    if label == "NOT CROSSING":
        return clamp(0.6 - dist / 20)
    if label == "CROSSING":
        return clamp(1.2 - dist / 8)
    return 0.0

def get_adas_action(risk, dist, label):
    if label == "CROSSING" and dist < BRAKE_DISTANCE and risk > 0.7:
        return "EMERGENCY BRAKE"
    elif label == "CROSSING" and dist < WARNING_DISTANCE and risk > 0.4:
        return "WARNING"
    return "MONITOR"

# -----------------------------
# CSV SETUP
# -----------------------------
with open(CSV_PATH, mode="w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["frame", "pedestrian", "x", "y", "prediction", "distance", "risk", "action"])

# -----------------------------
# PLOT SETUP
# -----------------------------
fig, ax = plt.subplots(figsize=(8, 8))
ax.set_xlim(-2, 10)
ax.set_ylim(-2, 10)
ax.set_title("Pedestrian Intention Prediction ADAS")
ax.set_xlabel("X Position")
ax.set_ylabel("Y Position")
ax.grid(True)

# simple road
ax.axhspan(-1, 1, alpha=0.2)
ax.axvline(x=0, linestyle="--", alpha=0.5)

car_plot, = ax.plot([], [], "bs", markersize=12, label="Car")

ped_plots = {}
ped_colors = ["ro", "go", "mo"]
for i, ped_name in enumerate(pedestrians.keys()):
    ped_plots[ped_name], = ax.plot([], [], ped_colors[i], markersize=10, label=ped_name)

status_text = ax.text(2.2, 9.2, "", fontsize=10, bbox=dict(facecolor="white", alpha=0.8))
top_risk_text = ax.text(2.2, 6.8, "", fontsize=10, bbox=dict(facecolor="white", alpha=0.8))

ax.legend()

# -----------------------------
# INIT
# -----------------------------
def init():
    car_plot.set_data([CAR_POS[0]], [CAR_POS[1]])
    for ped_plot in ped_plots.values():
        ped_plot.set_data([], [])
    status_text.set_text("")
    top_risk_text.set_text("")
    return [car_plot, status_text, top_risk_text] + list(ped_plots.values())

# -----------------------------
# UPDATE
# -----------------------------
def update(frame):
    all_results = []

    for ped_name, positions in pedestrians.items():
        ped_pos = positions[frame]
        ped_plots[ped_name].set_data([ped_pos[0]], [ped_pos[1]])

        if frame == 0:
            label = "UNKNOWN"
            dist = distance(ped_pos, CAR_POS)
        else:
            old_pos = positions[frame - 1]
            label = predict_intention(old_pos, ped_pos, CAR_POS)
            dist = distance(ped_pos, CAR_POS)

        risk = calculate_risk(label, dist)
        action = get_adas_action(risk, dist, label)

        all_results.append({
            "name": ped_name,
            "pos": ped_pos,
            "label": label,
            "dist": dist,
            "risk": risk,
            "action": action
        })

        with open(CSV_PATH, mode="a", newline="") as file:
            writer = csv.writer(file)
            writer.writerow([
                frame,
                ped_name,
                ped_pos[0],
                ped_pos[1],
                label,
                round(dist, 2),
                round(risk, 2),
                action
            ])

    highest_risk = max(all_results, key=lambda x: x["risk"])
    overall_action = highest_risk["action"]

    if overall_action == "EMERGENCY BRAKE":
        car_plot.set_markersize(18)
    else:
        car_plot.set_markersize(12)

    summary_lines = []
    for result in all_results:
        summary_lines.append(
            f'{result["name"]}: {result["label"]}, d={result["dist"]:.2f}, risk={result["risk"]:.2f}'
        )

    status_text.set_text("\n".join(summary_lines))

    top_risk_text.set_text(
        f'Highest Risk: {highest_risk["name"]}\n'
        f'Position: {highest_risk["pos"]}\n'
        f'Risk Score: {highest_risk["risk"]:.2f}\n'
        f'ADAS Action: {overall_action}'
    )

    return [car_plot, status_text, top_risk_text] + list(ped_plots.values())

# -----------------------------
# RUN
# -----------------------------
num_frames = len(next(iter(pedestrians.values())))

ani = FuncAnimation(
    fig,
    update,
    frames=num_frames,
    init_func=init,
    interval=900,
    repeat=False
)

plt.savefig(IMG_PATH)
plt.show()

print(f"Saved image to: {IMG_PATH}")
print(f"Saved CSV log to: {CSV_PATH}")