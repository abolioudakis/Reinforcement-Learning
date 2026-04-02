import random
import numpy as np
from collections import defaultdict
import matplotlib.pyplot as plt
import seaborn as sns

# random.seed(38)
# np.random.seed(38)

# --------------------------------------
# Environment Definitions (Standard + Counting)
# --------------------------------------

class BlackjackEnv:
    def __init__(self):
        self.reset_deck()

    def reset_deck(self):
        self.deck = [1,2,3,4,5,6,7,8,9,10,10,10,10] * 4
        random.shuffle(self.deck)

    def draw_card(self):
        if len(self.deck) == 0:
            self.reset_deck()
        return self.deck.pop()

    def draw_hand(self):
        return [self.draw_card(), self.draw_card()]

    def usable_ace(self, hand):
        return 1 in hand and sum(hand) + 10 <= 21

    def hand_value(self, hand):
        total = sum(hand)
        if self.usable_ace(hand):
            return total + 10, True
        return total, False

    def reset(self):
        self.reset_deck()
        self.player_hand = self.draw_hand()
        self.dealer_hand = self.draw_hand()
        self.done = False
        return self._get_obs()

    def step(self, action):
        if action == 1:  # HIT
            self.player_hand.append(self.draw_card())
            player_total, _ = self.hand_value(self.player_hand)
            if player_total > 21:
                return self._get_obs(), -1, True
            return self._get_obs(), 0, False
        else:  # STAY
            return self._dealer_turn()

    def _dealer_turn(self):
        while True:
            dealer_total, _ = self.hand_value(self.dealer_hand)
            if dealer_total < 17:
                self.dealer_hand.append(self.draw_card())
            else:
                break

        player_total, _ = self.hand_value(self.player_hand)
        dealer_total, _ = self.hand_value(self.dealer_hand)

        if dealer_total > 21 or player_total > dealer_total:
            return self._get_obs(), 1, True
        elif player_total < dealer_total:
            return self._get_obs(), -1, True
        else:
            return self._get_obs(), 0, True

    def _get_obs(self):
        player_total, usable_ace = self.hand_value(self.player_hand)
        dealer_show = self.dealer_hand[0]
        return (player_total, dealer_show, usable_ace)

    def render(self):
        player_total, _ = self.hand_value(self.player_hand)
        dealer_total, _ = self.hand_value(self.dealer_hand)
        print(f"Player: {self.player_hand} (Total: {player_total})")
        print(f"Dealer: {self.dealer_hand} (Total: {dealer_total})")

class BlackjackEnvCounting(BlackjackEnv):
    def __init__(self):
        super().__init__()
        self.count = 0

    def reset_deck(self):
        super().reset_deck()
        self.count = 0

    def draw_card(self):
        card = super().draw_card()
        if 2 <= card <= 6:
            self.count += 1
        elif card == 1 or card >= 10:
            self.count -= 1
        return card

    def decks_remaining(self):
        return max(len(self.deck) / 52, 1)

    def reset(self):
        if len(self.deck) < 10:
            self.reset_deck()
            #self.count = 0
        self.player_hand = self.draw_hand()
        self.dealer_hand = self.draw_hand()
        return self._get_obs()

    def get_count_state(self):
        if self.count > 4:
            return 'High'
        elif self.count < -4:
            return 'Low'
        return 'Neutral'

    def _get_obs(self):
        player_total, usable_ace = self.hand_value(self.player_hand)
        dealer_show = self.dealer_hand[0]
        normalized_count = int(self.count / self.decks_remaining())
        return (player_total, dealer_show, usable_ace, normalized_count)

    def render(self):
        player_total, _ = self.hand_value(self.player_hand)
        dealer_total, _ = self.hand_value(self.dealer_hand)
        print(f"Player: {self.player_hand} (Total: {player_total})")
        print(f"Dealer: {self.dealer_hand} (Total: {dealer_total})")
        print(f"Hi-Lo Count: {self.count}, Normalized Count: {int(self.count / self.decks_remaining())}")

# --------------------------------------
# Human Player Interaction
# --------------------------------------

def play_blackjack(use_agent, Q=None):
    if use_agent and Q is None:
        print("Error: No agent provided for AI play")
        return 0
    
    env = BlackjackEnvCounting() if (use_agent and len(next(iter(Q.keys()))) == 4) else BlackjackEnv()
    state = env.reset()
    done = False
    
    print("\n--- NEW GAME ---")
    
    while not done:
        player_total, usable_ace = env.hand_value(env.player_hand)
        print(f"\nPlayer Hand: {env.player_hand} (Total: {player_total})")
        print(f"Dealer Shows: {env.dealer_hand[0]}")
        if hasattr(env, 'count'):
            print(f"Hi-Lo Count: {env.count}")
        
        if use_agent:
            action = np.argmax(Q[state])
            print(f"Agent chooses to {'HIT' if action == 1 else 'STAY'}")
        else:
            while True:
                choice = input("Choose action: (1) Hit or (2) Stay: ").strip()
                if choice in ['1', '2']:
                    action = int(choice) - 1  # Convert to 0 or 1
                    break
                print("Invalid input. Please enter 1 or 2.")
        
        state, reward, done = env.step(action)
        
        if done:
            print("\n--- FINAL RESULT ---")
            env.render()
            if reward == 1:
                print("You win!")
                return 1
            elif reward == 0:
                print("Push (tie)")
                return 0
            else:
                print("You lose!")
                return -1
    return 0

# --------------------------------------
# Q-Learning Trainer with Rendering and Logging
# --------------------------------------

def epsilon_greedy_policy(Q, state, epsilon):
    if np.random.rand() < epsilon:
        return np.random.choice([0, 1])  # 0 = stay, 1 = hit
    return np.argmax(Q[state])

def train_q_learning(env, num_episodes=2000000, initial_alpha=0.1, gamma=1.0, epsilon=0.1, render_interval=200000, print_interval=200000, min_alpha=0.001):
    Q = defaultdict(lambda: np.zeros(2))
    win_count = 0
    stats = []
    
    for episode in range(num_episodes):
        # Decay alpha linearly over episodes with starting value 0.1 and minimum value 0.001
        alpha = max(min_alpha, initial_alpha - (initial_alpha - min_alpha) * (episode / num_episodes))
        state = env.reset()
        done = False
        render_this = (episode % render_interval == 0)

        if render_this:
            print(f"\n--- Rendered Episode {episode} ---")
            print(f"Start: Player: {env.player_hand}, Dealer: [{env.dealer_hand[0]}, '?']")
            if hasattr(env, "count"):
                print(f"Hi-Lo Count: {env.count}, Count State: {env.get_count_state()}")

        while not done:
            action = epsilon_greedy_policy(Q, state, epsilon)
            next_state, reward, done = env.step(action)

            if render_this:
                print(f"Action: {'STAY' if action == 0 else 'HIT'}")
                print(f"Player Hand: {env.player_hand} (Total: {env.hand_value(env.player_hand)[0]})")

            if done:
                Q[state][action] += alpha * (reward - Q[state][action])
            else:
                Q[state][action] += alpha * (reward + gamma * np.max(Q[next_state]) - Q[state][action])
            state = next_state

        if reward == 1:
            win_count += 1

        if (episode + 1) % print_interval == 0:
            win_rate = (win_count / print_interval) * 100
            stats.append((episode + 1, win_rate))
            print(f"Episode {episode + 1}: Win % = {win_rate:.2f}")
            win_count = 0
    return Q, stats

def evaluate_agent(env, Q, num_episodes=10000):
    wins = 0
    draws = 0
    losses = 0

    for _ in range(num_episodes):
        state = env.reset()
        done = False
        while not done:
            action = np.argmax(Q[state])
            state, reward, done = env.step(action)
        if reward == 1:
            wins += 1
        elif reward == 0:
            draws += 1
        else:
            losses += 1

    total = wins + draws + losses
    print(f"\nEvaluation over {total} games:")
    print(f"Win Rate  : {wins / total:.2%}")
    print(f"Draw Rate : {draws / total:.2%}")
    print(f"Loss Rate : {losses / total:.2%}")
    return wins, draws, losses


# --------------------------------------
# Plotting Functions
# --------------------------------------

def plot_training_curve(stats_list, labels):
    plt.figure(figsize=(10,6))
    for stats, label in zip(stats_list, labels):
        episodes, win_rates = zip(*stats)
        plt.plot(episodes, win_rates, label=label)
    plt.xlabel("Episodes")
    plt.ylabel("Win Rate (%)")
    plt.title("Training Win Rate Over Time")
    plt.legend()
    plt.grid(True)
    plt.show()

def plot_final_performance(wins_losses_draws, labels):
    metrics = ['Wins', 'Draws', 'Losses']
    x = np.arange(len(labels))
    width = 0.25
    wins, draws, losses = zip(*wins_losses_draws)

    plt.figure(figsize=(10,6))
    plt.bar(x - width, wins, width, label='Wins')
    plt.bar(x, draws, width, label='Draws')
    plt.bar(x + width, losses, width, label='Losses')
    plt.xticks(x, labels)
    plt.ylabel("Count")
    plt.title("Final Evaluation Results")
    plt.legend()
    plt.show()

def plot_q_policy_heatmap(Q, usable_ace=False, count_mode=False):
    data = np.zeros((10, 10))
    for player in range(12, 22):
        for dealer in range(1, 11):
            state = (player, dealer, usable_ace)
            if count_mode:
                state = (player, dealer, usable_ace, 0)  # Example: neutral count
            if state in Q:
                data[player-12][dealer-1] = np.argmax(Q[state])
            else:
                data[player-12][dealer-1] = -1  # Not visited
    plt.figure(figsize=(10, 6))
    sns.heatmap(data, annot=True, cmap="coolwarm", xticklabels=range(1,11), yticklabels=range(12,22))
    plt.title(f"Q-Policy Heatmap (Usable Ace={usable_ace}, Count Mode={count_mode})")
    plt.xlabel("Dealer Showing")
    plt.ylabel("Player Sum")
    plt.show()


if __name__ == '__main__':
    score = 0
    Q_basic = None
    Q_count = None
    
    while True:
        print("\n1. Play as human")
        print("2. Watch agent play")
        print("3. Train and evaluate agents")
        print("4. Exit")
        choice = input("Choose an option: ").strip()

        if choice == '1':
            result = play_blackjack(use_agent=False)
            score += result
            print("Current score:", score)
        elif choice == '2':
            if Q_basic is None or Q_count is None:
                print("Please train agents first (option 3)")
                continue
            print("\n1. Watch basic agent")
            print("2. Watch counting agent")
            agent_choice = input("Choose agent: ").strip()
            if agent_choice == '1':
                result = play_blackjack(use_agent=True, Q=Q_basic)
            elif agent_choice == '2':
                result = play_blackjack(use_agent=True, Q=Q_count)
            else:
                print("Invalid choice")
        elif choice == '3':
            print("Training agents...")
            # Train without counting
            env_basic = BlackjackEnv()
            Q_basic, stats_basic = train_q_learning(env_basic, num_episodes=2000000)
            print("Evaluating basic agent...")
            eval_basic = evaluate_agent(env_basic, Q_basic)

            # Train with counting
            env_count = BlackjackEnvCounting()
            Q_count, stats_count = train_q_learning(env_count, num_episodes=2000000)
            print("Evaluating counting agent...")
            eval_count = evaluate_agent(env_count, Q_count)
            
            # Plot results
            plot_training_curve([stats_basic, stats_count], labels=["No Counting", "With Counting"])
            plot_final_performance([eval_basic, eval_count], labels=["No Counting", "With Counting"])
            plot_q_policy_heatmap(Q_basic, usable_ace=True, count_mode=False)
            plot_q_policy_heatmap(Q_basic, usable_ace=False, count_mode=False)
            plot_q_policy_heatmap(Q_count, usable_ace=True, count_mode=True)
            plot_q_policy_heatmap(Q_count, usable_ace=False, count_mode=True)
        elif choice == '4':
            print("Thank you for playing!")
            break