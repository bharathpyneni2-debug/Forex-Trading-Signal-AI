import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "outputs" / "forex_technical_indicators.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
REPORT_DIR = BASE_DIR / "reports"

OUTPUT_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

# Q-learning parameters
ACTIONS = [-1, 0, 1]  # SELL, HOLD, BUY
ALPHA = 0.1
GAMMA = 0.95
EPSILON = 1.0
EPSILON_DECAY = 0.995
MIN_EPSILON = 0.05
EPISODES = 300

# Load data
df = pd.read_csv(DATA_PATH)
df["DateTime"] = pd.to_datetime(df["DateTime"])
df = df.sort_values("DateTime").reset_index(drop=True)

required = [
    "Close", "RSI_14", "SMA_20", "SMA_50",
    "MACD", "MACD_Signal", "Spread"
]

df = df.dropna(subset=required).copy()
df = df.reset_index(drop=True)

# Create discrete market states
def get_state(row):
    if row["RSI_14"] < 30:
        rsi_state = 0
    elif row["RSI_14"] < 70:
        rsi_state = 1
    else:
        rsi_state = 2

    trend_state = int(row["SMA_20"] > row["SMA_50"])
    macd_state = int(row["MACD"] > row["MACD_Signal"])

    return (rsi_state, trend_state, macd_state)

states = [get_state(row) for _, row in df.iterrows()]

# Chronological split
split = int(len(df) * 0.70)
train_df = df.iloc[:split].reset_index(drop=True)
test_df = df.iloc[split:].reset_index(drop=True)

train_states = states[:split]
test_states = states[split:]

# Q-table
unique_states = set(states)
q_table = {
    state: np.zeros(len(ACTIONS))
    for state in unique_states
}

# Reward function
# Assumption: Spread is measured in pips.
# EUR/USD: 1 pip = 0.0001.
def calculate_reward(current_row, next_row, action, previous_action):
    price_return = (
        next_row["Close"] - current_row["Close"]
    ) / current_row["Close"]

    trading_return = action * price_return

    position_change = abs(action - previous_action)

    transaction_cost = (
        position_change
        * current_row["Spread"]
        * 0.0001
        / current_row["Close"]
    )

    return trading_return - transaction_cost

# Train Q-learning agent
epsilon = EPSILON
training_rewards = []

for episode in range(EPISODES):
    total_reward = 0
    previous_action = 0

    for i in range(len(train_df) - 1):
        state = train_states[i]
        next_state = train_states[i + 1]

        if np.random.random() < epsilon:
            action_index = np.random.randint(len(ACTIONS))
        else:
            action_index = np.argmax(q_table[state])

        action = ACTIONS[action_index]

        reward = calculate_reward(
            train_df.iloc[i],
            train_df.iloc[i + 1],
            action,
            previous_action
        )

        next_best = np.max(q_table[next_state])

        q_table[state][action_index] += ALPHA * (
            reward + GAMMA * next_best
            - q_table[state][action_index]
        )

        total_reward += reward
        previous_action = action

    training_rewards.append(total_reward)
    epsilon = max(MIN_EPSILON, epsilon * EPSILON_DECAY)

# Out-of-sample testing
results = []
previous_action = 0

for i in range(len(test_df) - 1):
    state = test_states[i]

    action_index = np.argmax(q_table[state])
    action = ACTIONS[action_index]

    reward = calculate_reward(
        test_df.iloc[i],
        test_df.iloc[i + 1],
        action,
        previous_action
    )

    results.append({
        "DateTime": test_df.iloc[i]["DateTime"],
        "Close": test_df.iloc[i]["Close"],
        "Action": action,
        "Signal": {
            -1: "SELL",
            0: "HOLD",
            1: "BUY"
        }[action],
        "Reward": reward
    })

    previous_action = action

results_df = pd.DataFrame(results)

results_df["Cumulative_Reward"] = (
    results_df["Reward"].cumsum()
)

results_df["Strategy_Return"] = results_df["Reward"]

results_df.to_csv(
    OUTPUT_DIR / "reinforcement_learning_results.csv",
    index=False
)

# Summary
total_reward = results_df["Reward"].sum()
winning_periods = (results_df["Reward"] > 0).sum()
losing_periods = (results_df["Reward"] < 0).sum()

print("\nREINFORCEMENT LEARNING RESULTS")
print("=" * 45)
print("Training records:", len(train_df))
print("Testing records:", len(test_df))
print("Episodes:", EPISODES)
print("Q-table states:", len(q_table))
print("Total test reward:", round(total_reward, 6))
print("Winning periods:", winning_periods)
print("Losing periods:", losing_periods)

print("\nACTION DISTRIBUTION")
print(results_df["Signal"].value_counts())

# Save reward chart
plt.figure(figsize=(10, 5))
plt.plot(training_rewards)
plt.title("Q-Learning Training Rewards")
plt.xlabel("Episode")
plt.ylabel("Total Reward")
plt.grid(True)
plt.tight_layout()
plt.savefig(
    REPORT_DIR / "rl_training_rewards.png"
)
plt.close()

# Save cumulative reward chart
plt.figure(figsize=(10, 5))
plt.plot(results_df["Cumulative_Reward"])
plt.title("Q-Learning Out-of-Sample Cumulative Reward")
plt.xlabel("Test Period")
plt.ylabel("Cumulative Reward")
plt.grid(True)
plt.tight_layout()
plt.savefig(
    REPORT_DIR / "rl_cumulative_reward.png"
)
plt.close()

print("\nRL charts saved in reports folder.")
print("RL results saved in outputs folder.")