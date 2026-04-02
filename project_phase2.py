import random
import numpy as np
from collections import defaultdict, deque
import matplotlib.pyplot as plt
import seaborn as sns
from enum import Enum
from collections import Counter
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

# Set seeds for reproducibility
random.seed(38)
np.random.seed(38)
torch.manual_seed(38)

# Check for GPU availability
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Define actions as an Enum for better readability
class Action(Enum):
    STICK = 0
    HIT = 1
    DOUBLE_DOWN = 2
    SPLIT = 3

# In test2.py, add these functions
import os

# Helper function to convert action index to text
def action_to_text(action_index):
    actions = {0: 'Stand', 1: 'Hit', 2: 'Double', 3: 'Split', 4: 'Bet'}
    return actions.get(action_index, 'Unknown')

def get_agent_action(q_network, state, legal_actions):
    """
    Returns the greedy action for a given state using the trained Q-network, considering only legal actions.
    """
    # Convert state to a PyTorch tensor and move to device
    state_tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(device)
    
    # Set the network to evaluation mode
    q_network.eval()
    
    # Get the Q-values from the network
    with torch.no_grad():
        q_values_all_actions = q_network(state_tensor)
        
        # Filter Q-values for legal actions only
        legal_q_values = {}
        for action_idx in legal_actions:
            # Ensure action_idx is within the bounds of the Q-value output tensor
            if 0 <= action_idx < q_values_all_actions.shape[1]:
                legal_q_values[action_idx] = q_values_all_actions[0, action_idx].item()
            else:
                # This warning should ideally not trigger if legal_actions are correctly defined.
                print(f"Warning: Attempted to get Q-value for out-of-bounds action index {action_idx}.")

        # Fallback: If no legal actions are provided or filtering results in an empty set,
        # which should not happen in typical Blackjack scenarios (Hit/Stand are almost always available).
        if not legal_q_values:
            # Default to STAND (Action.STICK.value) as a safe fallback
            return Action.STICK.value 
        
        # Return the action with the maximum Q-value among legal actions
        action = max(legal_q_values, key=legal_q_values.get)
    
    return action

def verify_agent_policy(q_network, env):
    """
    Verifies the agent's playing policy against known basic strategy and card counting deviations.
    """
    print("\n--- Verifying Agent's Playing Policy ---")

    # Define test scenarios (State: [player_sum, dealer_card_value, usable_ace, true_count])
    # The 'expected' action is the optimal decision for that state.
    # Note: Split action is not tested here as it requires a specific hand composition not explicitly
    # defined in these simplified test states.
    test_scenarios = [
        # --- Basic Strategy Checks (True Count around 0) ---
        {'state': [16, 10, 0, 0.5], 'expected': 1, 'desc': 'Hard 16 vs Dealer 10 (TC=0, Hit)'},
        {'state': [11, 6, 0, -0.5], 'expected': 2, 'desc': 'Hard 11 vs Dealer 6 (TC=0, Double)'},
        {'state': [17, 7, 1, 0.0], 'expected': 1, 'desc': 'Soft 17 vs Dealer 7 (TC=0, Hit)'},
        {'state': [18, 8, 1, 0.0], 'expected': 0, 'desc': 'Soft 18 vs Dealer 8 (TC=0, Stand)'},
        {'state': [12, 4, 0, 0.0], 'expected': 0, 'desc': 'Hard 12 vs Dealer 4 (TC=0, Stand)'},
        
        # --- Card Counting Deviation Checks (Illustrious 18) ---
        {'state': [16, 10, 0, 1.0], 'expected': 0, 'desc': 'Hard 16 vs 10 (TC=+1, Stand)'}, # Famous deviation
        {'state': [15, 10, 0, 4.0], 'expected': 0, 'desc': 'Hard 15 vs 10 (TC=+4, Stand)'},
        {'state': [10, 10, 0, 4.0], 'expected': 2, 'desc': 'Hard 10 vs 10 (TC=+4, Double)'},
        
        # --- Double Down Deviations ---
        {'state': [9, 2, 0, 1.0], 'expected': 1, 'desc': 'Hard 9 vs 2 (TC=+1, Hit)'}, # Deviation to Double is at TC>1
        {'state': [9, 2, 0, 2.0], 'expected': 2, 'desc': 'Hard 9 vs 2 (TC=+2, Double)'},
    ]

    correct_count = 0
    
    for scenario in test_scenarios:
        state_sum, dealer_card, usable_ace, true_count = scenario['state']
        
        # Construct the state vector in the normalized format expected by the DQN network.
        # This directly mirrors the _get_obs() method of BlackjackEnvAdvCountingDRL.
        state_vector = np.array([
            state_sum / 21.0,         # Normalized player sum
            dealer_card / 10.0,       # Normalized dealer card
            float(usable_ace),        # 1.0 or 0.0
            true_count / 10.0         # True count, scaled.
        ], dtype=np.float32)

        # Determine legal actions for this specific test scenario.
        # For these verification scenarios, we assume a 2-card hand for Double Down potential.
        # SPLIT is generally not tested in these specific scenarios unless explicitly defined as a pair.
        current_legal_actions = [Action.STICK.value, Action.HIT.value]
        
        # Add Double Down if player_sum is appropriate for a 2-card hand
        if state_sum in [9, 10, 11]:
            current_legal_actions.append(Action.DOUBLE_DOWN.value)
        
        # SPLIT (Action.SPLIT.value = 3) is intentionally excluded from legal actions for these
        # test scenarios, as they do not specify pair hands. If you add a test scenario
        # for splitting (e.g., hand is [8,8]), you would add Action.SPLIT.value here.

        # Get the agent's action, considering only the legal actions for this scenario
        agent_action = get_agent_action(q_network, state_vector, current_legal_actions)
        
        print(f"Scenario: {scenario['desc']}")
        print(f"  State: Hand={state_sum}, Dealer={dealer_card}, UsableAce={bool(usable_ace)}, TC={true_count}")
        print(f"  Agent's Decision: {action_to_text(agent_action)}")
        print(f"  Optimal Decision: {action_to_text(scenario['expected'])}")
        
        if agent_action == scenario['expected']:
            print("  Result: CORRECT")
            correct_count += 1
        else:
            print("  Result: INCORRECT")
        print("-" * 30)

    print(f"\n--- Verification Complete ---")
    print(f"Correct Decisions: {correct_count} / {len(test_scenarios)}")
    print(f"Accuracy: {correct_count / len(test_scenarios) * 100:.2f}%")
# --------------------------------------
# Environment Definitions
# --------------------------------------

class BlackjackEnv:
    def __init__(self, max_bet, num_decks=4):
        self.max_bet = max_bet
        self.num_decks = num_decks
        self.reset_deck()
    
    def reset_deck(self):
        self.deck = [1,2,3,4,5,6,7,8,9,10,10,10,10] * self.num_decks
        random.shuffle(self.deck)
    
    def draw_card(self):
        # Reshuffle if the deck is running low
        if len(self.deck) < 20: # Threshold for reshuffling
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
    
    def is_blackjack(self, hand):
        return len(hand) == 2 and self.hand_value(hand)[0] == 21
    
    def reset(self, initial_bet=1):
        if initial_bet is not None and (initial_bet < 1 or initial_bet > self.max_bet):
            raise ValueError(f"Bet must be between 1 and {self.max_bet}")
            
        self.reset_deck()
        self.player_hands = [self.draw_hand()]
        self.dealer_hand = self.draw_hand()
        self.current_bets = [initial_bet if initial_bet is not None else 1]
        self.active_hand_idx = 0
        self.done = False
        self.doubled_down = [False]
        return self._get_obs()
    
    def step(self, action):
        if self.done:
            raise ValueError("Episode has already ended")
            
        current_hand = self.player_hands[self.active_hand_idx]
        
        if action == Action.HIT.value:
            current_hand.append(self.draw_card())
            player_total, _ = self.hand_value(current_hand)
            if player_total > 21:
                return self._handle_hand_completion(-self.current_bets[self.active_hand_idx])
            return self._get_obs(), 0, False
            
        elif action == Action.STICK.value:
            return self._handle_hand_completion(0)
            
        elif action == Action.DOUBLE_DOWN.value:
            if len(current_hand) != 2:
                raise ValueError("Can only double down on first move")
                
            self.current_bets[self.active_hand_idx] *= 2
            self.doubled_down[self.active_hand_idx] = True
            current_hand.append(self.draw_card())
            player_total, _ = self.hand_value(current_hand)
            
            if player_total > 21:
                return self._handle_hand_completion(-self.current_bets[self.active_hand_idx])
            else:
                return self._handle_hand_completion(0)
                
        elif action == Action.SPLIT.value:
            if len(current_hand) != 2 or current_hand[0] != current_hand[1]:
                raise ValueError("Can only split pairs on first move")
                
            card = current_hand[0]
            self.player_hands.pop(self.active_hand_idx)
            self.player_hands.insert(self.active_hand_idx, [card, self.draw_card()])
            self.player_hands.insert(self.active_hand_idx + 1, [card, self.draw_card()])
            
            original_bet = self.current_bets.pop(self.active_hand_idx)
            self.current_bets.insert(self.active_hand_idx, original_bet)
            self.current_bets.insert(self.active_hand_idx + 1, original_bet)
            
            original_doubled = self.doubled_down.pop(self.active_hand_idx)
            self.doubled_down.insert(self.active_hand_idx, original_doubled)
            self.doubled_down.insert(self.active_hand_idx + 1, original_doubled)
            
            return self._get_obs(), 0, False
            
        else:
            raise ValueError("Invalid action")
    
    def _handle_hand_completion(self, hand_reward):
        self.active_hand_idx += 1
        
        if self.active_hand_idx < len(self.player_hands):
            return self._get_obs(), 0, False
        else:
            return self._dealer_turn()
    
    def _dealer_turn(self):
        dealer_total, _ = self.hand_value(self.dealer_hand)
        
        while dealer_total < 17:
            self.dealer_hand.append(self.draw_card())
            dealer_total, _ = self.hand_value(self.dealer_hand)
        
        total_reward = 0
        dealer_blackjack = self.is_blackjack(self.dealer_hand)
        
        for i, hand in enumerate(self.player_hands):
            player_total, _ = self.hand_value(hand)
            player_blackjack = self.is_blackjack(hand)
            
            if player_total > 21:
                total_reward -= self.current_bets[i]
            elif dealer_total > 21:
                total_reward += self.current_bets[i]
            elif player_blackjack and not dealer_blackjack:
                total_reward += self.current_bets[i] * 1.5
            elif dealer_blackjack and not player_blackjack:
                total_reward -= self.current_bets[i]
            elif player_total > dealer_total:
                total_reward += self.current_bets[i]
            elif player_total < dealer_total:
                total_reward -= self.current_bets[i]
        
        # This is the terminal state observation, which might be None
        return self._get_obs(), total_reward, True
    
    def _get_obs(self):
        if self.active_hand_idx >= len(self.player_hands):
            return None
            
        current_hand = self.player_hands[self.active_hand_idx]
        player_total, usable_ace = self.hand_value(current_hand)
        dealer_show = self.dealer_hand[0]
        doubled_down = self.doubled_down[self.active_hand_idx]
        
        # This is the raw observation tuple
        return (player_total, dealer_show, usable_ace, int(doubled_down))
    
    def get_legal_actions(self):
        if self.active_hand_idx >= len(self.player_hands):
            return []
            
        current_hand = self.player_hands[self.active_hand_idx]
        actions = [Action.STICK.value, Action.HIT.value]
        
        if len(current_hand) == 2:
            actions.append(Action.DOUBLE_DOWN.value)
            if current_hand[0] == current_hand[1]:
                actions.append(Action.SPLIT.value)
                
        return actions
    
    def render(self):
        print("\nCurrent Game State:")
        print(f"Dealer Shows: {self.dealer_hand[0]}")
        
        for i, hand in enumerate(self.player_hands):
            total, _ = self.hand_value(hand)
            status = "(Active)" if i == self.active_hand_idx else ""
            print(f"Hand {i+1}{status}: {hand} (Total: {total}), Bet: {self.current_bets[i]}")
        
        if hasattr(self, 'count'):
            print(f"Hi-Lo Count: {self.count}")

# ----------------------------------------
# Counting Environment
# ----------------------------------------

class BlackjackEnvCounting(BlackjackEnv):
    def __init__(self, max_bet, num_decks=4):
        super().__init__(max_bet, num_decks)
        self.count = 0
    
    def reset_deck(self):
        super().reset_deck()
        self.count = 0
    
    def draw_card(self):
        card = super().draw_card()
        if 2 <= card <= 6:
            self.count += 1
        elif card == 1 or card == 10:
            self.count -= 1
        return card
        
    def get_count_state(self):
        true_count = self.count
        if true_count > 3:
            return 'High'
        elif true_count < -3:
            return 'Low'
        return 'Neutral'
    
    def _get_obs(self):
        base_obs = super()._get_obs()
        if base_obs is None:
            return None
        
        count_state = self.get_count_state()
        return (*base_obs, count_state)
    
    def render(self):
        super().render()
        print(f"Normalized Count: {int(self.count)}")

    def reset(self, initial_bet=1):
        # Preserve count between rounds, only reset deck if needed
        if len(self.deck) < 20:
            self.reset_deck()

        if initial_bet is not None and (initial_bet < 1 or initial_bet > self.max_bet):
            raise ValueError(f"Bet must be between 1 and {self.max_bet}")
        
        self.player_hands = [self.draw_hand()]
        self.dealer_hand = self.draw_hand()
        self.current_bets = [initial_bet if initial_bet is not None else 1]
        self.active_hand_idx = 0
        self.done = False
        self.doubled_down = [False]
        return self._get_obs()

# ---------------------------------------
# Advanced Counting Environment (for DRL)
# ---------------------------------------

class BlackjackEnvAdvCountingDRL(BlackjackEnvCounting):

    # In BlackjackEnvAdvCountingDRL.py, inside the class definition, add this method:
    def _can_split(self, hand):
        """
        Checks if a hand can be split.
        A hand can be split if it has two cards of the same rank.
        """
        # A split is only possible on the first move with exactly two cards
        # and if the card values are the same.
        return len(hand) == 2 and hand[0] == hand[1]

    # In BlackjackEnvAdvCountingDRL.py, inside the class definition, add this method:
    def _get_final_reward(self):
        """
        Calculates the total reward for all player hands at the end of the round.
        This is called after the dealer's turn.
        """
        total_reward = 0.0
        dealer_sum = self._get_hand_sum(self.dealer_hand)
        dealer_is_blackjack = (dealer_sum == 21 and len(self.dealer_hand) == 2)
        dealer_is_bust = dealer_sum > 21
        
        # Iterate through each of the player's hands
        for i, hand in enumerate(self.player_hands):
            player_sum = self._get_hand_sum(hand)
            bet = self.current_bets[i]
            
            # If the player hand already busted, they lost that bet
            if player_sum > 21:
                total_reward -= bet
                continue # Move to the next hand, as this one is done
            
            player_is_blackjack = (player_sum == 21 and len(hand) == 2)
            
            # Now compare the player's hand to the dealer's hand
            if dealer_is_bust:
                # Player wins if the dealer busts and the player didn't
                total_reward += bet
            elif player_sum > dealer_sum:
                # Player wins if their sum is higher than the dealer's
                # Check for Blackjack payout (3:2)
                if player_is_blackjack and not dealer_is_blackjack:
                    total_reward += bet * 1.5 # Blackjack pays 3:2
                else:
                    total_reward += bet
            elif player_sum < dealer_sum:
                # Player loses if their sum is lower than the dealer's
                total_reward -= bet
            else: # Push (player_sum == dealer_sum)
                # Player gets their bet back
                total_reward += 0
        
        return total_reward
    
    def _get_hand_sum(self, hand):
        """
        Calculates the sum of a hand, treating Aces as 11 or 1.
        """
        hand_sum = sum(hand)
        num_aces = hand.count(11)  # Count the number of Aces (which are initialized as 11)
        
        # If the hand sum is over 21 and there are Aces, convert Aces from 11 to 1
        while hand_sum > 21 and num_aces > 0:
            hand_sum -= 10
            num_aces -= 1
        
        return hand_sum
    def __init__(self, max_bet, num_decks=1):
        super().__init__(max_bet, num_decks)
        self.count = 0

    def decks_remaining(self):
        # Total cards in the shoe = 52 * num_decks
        return max(len(self.deck) / (52.0 * self.num_decks), 0.01)

    def step(self, action):
        decks_remaining = self.decks_remaining()
        true_count = self.count / decks_remaining if decks_remaining > 0 else 0
        # Initialize a shaping reward variable
        shaping_reward = 0.0

        # Process player's turn
        if self.active_hand_idx >= len(self.player_hands):
            # This case should not be reached if the active hand is managed correctly, but as a safeguard
            return self._get_obs(), 0, True, False, {}

        current_hand = self.player_hands[self.active_hand_idx]

        # --- Check for early bust before action for safety ---
        if sum(current_hand) > 21:
            self.done = True
            return self._get_obs(), -self.current_bets[self.active_hand_idx], True, False, {}

        # --- Action processing ---
        if action == 0:  # Stand
            # Provide shaping reward for standing on a good hand
            if self._get_hand_sum(current_hand) >= 17:
                shaping_reward += 0.01

            # Move to the next hand or dealer's turn
            self.active_hand_idx += 1
            if self.active_hand_idx >= len(self.player_hands):
                self._dealer_turn()
                reward = self._get_final_reward()
                self.done = True
            else:
                reward = 0
                self.done = False

        elif action == 1:  # Hit
            # Provide shaping reward for hitting on a hand that needs it
            current_sum = self._get_hand_sum(current_hand)
            if current_sum <= 11:
                shaping_reward += 0.01
            elif current_sum <= 16 and self.dealer_hand[0] >= 7:
                shaping_reward += 0.005 # A slight encouragement for tough hits

            card = self.draw_card()
            current_hand.append(card)

            # Check for bust
            if self._get_hand_sum(current_hand) > 21:
                reward = -self.current_bets[self.active_hand_idx]
                self.done = True
            else:
                reward = 0
                self.done = False

        elif action == 2:  # Double
            # Provide shaping reward for doubling on a profitable sum
            current_sum = self._get_hand_sum(current_hand)
            if current_sum in [10, 11] and true_count >= 1:
                 shaping_reward += 0.02 # A stronger hint for this high-value action
        
        # Check if doubling is possible
            if len(current_hand) == 2 and self.current_bets[self.active_hand_idx] <= self.max_bet / 2:
                self.current_bets[self.active_hand_idx] *= 2
                card = self.draw_card()
                current_hand.append(card)

                # A double always ends the hand for that hand
                self.active_hand_idx += 1
                if self.active_hand_idx >= len(self.player_hands):
                    self._dealer_turn()
                    reward = self._get_final_reward()
                    self.done = True
                else:
                    reward = 0
                    self.done = False
            else:
                # If doubling is not allowed, treat it as a Stand
                return self.step(0) # Recursively call step with the 'Stand' action

            # Check for bust after double
            if self._get_hand_sum(current_hand) > 21:
                reward = -self.current_bets[self.active_hand_idx - 1]
                self.done = True

        elif action == 3:  # Split
            # No shaping for split as it's complex and the reward is deferred
            if self._can_split(current_hand):
                hand1 = [current_hand[0], self.draw_card()]
                hand2 = [current_hand[1], self.draw_card()]
                self.player_hands = [hand1, hand2]
                self.current_bets = [self.current_bets[0]] * 2
                self.doubled_down = [False, False]
                self.active_hand_idx = 0
                reward = 0
                self.done = False
            else:
                # If splitting is not allowed, treat it as a Stand
                return self.step(0)
    
    # If the action is Bet (action 4), it is handled at the start of the round
        elif action == 4: # Bet
            # This action should not be taken within the step function, only at reset
            reward = 0
            self.done = False

        # Return the observation, total reward (final + shaping), and done status
        return self._get_obs(), reward + shaping_reward, self.done, False, {}

    def bet_strategy(self, min_bet=1):
        decks_remaining = self.decks_remaining()
        true_count = self.count / decks_remaining

        # Simple ramp-up strategy
        if true_count >= 5:
            return self.max_bet
        elif true_count >= 2:
            return min_bet * 4
        elif true_count >= 1:
            return min_bet * 2
        else:
            return min_bet

    def reset(self, initial_bet=None):
        # We reshuffle only if the deck is too small and a new round is starting.
        if len(self.deck) < 20:
            self.reset_deck()

        if initial_bet is None:
            initial_bet = self.bet_strategy(min_bet=1) # Use the betting strategy

        # Ensure the bet is within the valid range
        initial_bet = max(1, min(initial_bet, self.max_bet))
        
        self.player_hands = [self.draw_hand()]
        self.dealer_hand = self.draw_hand()
        self.current_bets = [initial_bet]
        self.active_hand_idx = 0
        self.done = False
        self.doubled_down = [False]
        return self._get_obs()
    
    def _get_obs(self):
        # This method is crucial for DRL - it must return a fixed-size numerical vector
        if self.active_hand_idx >= len(self.player_hands):
            # This is a terminal state, no observation to return
            return np.zeros(4) # Return a zero vector for consistency

        current_hand = self.player_hands[self.active_hand_idx]
        player_total, usable_ace = self.hand_value(current_hand)
        dealer_show = self.dealer_hand[0]
        
        # For DRL, we need a continuous true count, not a discretized state
        decks_remaining = self.decks_remaining()
        true_count = self.count / decks_remaining

        # The observation space for the network:
        # [player_total, dealer_show, usable_ace (0/1), true_count]
        # We normalize the inputs to help the network train better.
        # Player total: 4-21 -> scale to 0-1
        # Dealer show: 1-10 -> scale to 0-1
        # Usable ace: 0 or 1
        # True count: can be negative, scale to a reasonable range
        
        obs = np.array([
            player_total / 21.0,         # Normalized player sum
            dealer_show / 10.0,          # Normalized dealer card
            float(usable_ace),           # 1.0 or 0.0
            true_count / 10.0            # True count, scaled. Max 10 is a reasonable cap.
        ], dtype=np.float32)
        
        return obs

# --------------------------------------
# Tabular Q-Learning Components
# --------------------------------------

def train_q_learning(env, num_episodes=1000000, alpha=0.1, gamma=0.99, epsilon_start=1.0, epsilon_min=0.01, epsilon_decay=0.999995):
    Q = defaultdict(lambda: np.zeros(len(Action)))
    
    epsilon = epsilon_start
    episode_rewards = []
    
    print(f"\nStarting Tabular Q-Learning training for {type(env).__name__}...")
    
    for episode in range(num_episodes):
        state = env.reset(initial_bet=1) # Always bet 1 for policy learning
        done = False
        total_reward = 0
        
        while not done:
            # Epsilon-greedy action selection
            legal_actions = env.get_legal_actions()
            
            if np.random.rand() < epsilon:
                action = np.random.choice(legal_actions)
            else:
                q_values_for_state = Q[state]
                legal_q_values = {a: q_values_for_state[a] for a in legal_actions}
                action = max(legal_q_values, key=legal_q_values.get)
            
            next_state, reward, done = env.step(action)
            total_reward += reward
            
            # Q-learning update rule
            best_next_q = np.max([Q[next_state][a] for a in env.get_legal_actions()]) if next_state is not None else 0
            
            Q[state][action] += alpha * (reward + gamma * best_next_q - Q[state][action])
            
            state = next_state
            
        epsilon = max(epsilon_min, epsilon * epsilon_decay)
        episode_rewards.append(total_reward)
        
        if (episode + 1) % 100000 == 0:
            avg_reward = np.mean(episode_rewards[-100000:])
            print(f"Episode {episode + 1}: Avg Reward = {avg_reward:.4f}, Epsilon = {epsilon:.4f}, Q-table size: {len(Q)}")

    return Q, episode_rewards

def evaluate_agent(env, Q_table, num_episodes=100000):
    wins = 0
    draws = 0
    losses = 0
    total_winnings = 0
    total_bets = 0
    num_hands = 0
    
    for _ in range(num_episodes):
        state = env.reset(initial_bet=1)
        done = False
        
        while not done:
            legal_actions = env.get_legal_actions()
            
            if state in Q_table:
                q_values_for_state = Q_table[state]
                legal_q_values = {a: q_values_for_state[a] for a in legal_actions}
                action = max(legal_q_values, key=legal_q_values.get)
            else:
                action = np.random.choice(legal_actions) # Fallback to random if state not seen
            
            # Track bets
            total_bets += sum(env.current_bets)
            num_hands += len(env.player_hands)

            state, reward, done = env.step(action)
            
        total_winnings += reward
        
        if reward > 0:
            wins += 1
        elif reward == 0:
            draws += 1
        else:
            losses += 1
            
    total_games = wins + draws + losses
    avg_winnings = total_winnings / total_games
    avg_bet = total_bets / num_hands if num_hands > 0 else 0
    
    print("\n" + "="*50)
    print(f"Evaluation over {total_games:,} games")
    print("="*50)
    print(f"Win Rate  : {wins / total_games:.2%}")
    print(f"Loss Rate : {losses / total_games:.2%}")
    print(f"Draw Rate : {draws / total_games:.2%}")
    print(f"Average Winnings per Game: €{avg_winnings:.4f}")
    print(f"Average Bet per Hand: €{avg_bet:.2f}")
    
    return {'wins': wins, 'losses': losses, 'draws': draws, 'avg_winnings': avg_winnings, 'avg_bet': avg_bet}

# --------------------------------------
# DRL Components (DQN) with PyTorch
# --------------------------------------

class DQN(nn.Module):
    def __init__(self, state_size, action_size):
        super(DQN, self).__init__()
        self.fc1 = nn.Linear(state_size, 256) # Increased neurons
        self.fc2 = nn.Linear(256, 128)      # Hidden layer
        self.fc3 = nn.Linear(128, action_size)

    def forward(self, state):
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        return self.fc3(x)

class ReplayBuffer:
    """A simple replay buffer to store experiences."""
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)
    
    def add(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size):
        if len(self.buffer) < batch_size:
            return None
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        
        # Convert numpy arrays to torch tensors and move to device
        states = torch.tensor(np.array(states), dtype=torch.float32).to(device)
        actions = torch.tensor(np.array(actions), dtype=torch.long).unsqueeze(-1).to(device)
        rewards = torch.tensor(np.array(rewards), dtype=torch.float32).to(device)
        next_states = torch.tensor(np.array(next_states), dtype=torch.float32).to(device)
        dones = torch.tensor(np.array(dones), dtype=torch.float32).to(device)
        
        return states, actions, rewards, next_states, dones

def train_dqn_agent(env, num_episodes, gamma=0.98, initial_epsilon=1.0, min_epsilon=0.001, epsilon_decay=0.99999,
                    replay_buffer_size=100000, batch_size=32, target_update_freq=1000, print_interval=1000, lr=0.0001):
    
    # DRL-specific parameters
    # Reset the environment once to initialize all attributes before getting the state shape ---
    initial_obs = env.reset() 
    state_shape = initial_obs.shape
    # --------------------------------------------------------------------------------------------------
    
    num_actions = len(Action)

    # Build main Q-network and target Q-network
    q_network = DQN(state_shape[0], num_actions).to(device)
    target_q_network = DQN(state_shape[0], num_actions).to(device)
    target_q_network.load_state_dict(q_network.state_dict())
    
    # Optimizer and loss function
    optimizer = optim.Adam(q_network.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    
    replay_buffer = ReplayBuffer(replay_buffer_size)
    
    epsilon = initial_epsilon
    episode_rewards = []
    
    print(f"\nStarting PyTorch DQN training for {type(env).__name__}...")
    
    # The first state is already obtained from the initial reset above
    state_np = initial_obs
    state = torch.tensor(state_np, dtype=torch.float32).unsqueeze(0).to(device)
    
    for episode in range(num_episodes):
        # We need to call reset again at the start of each episode in the loop
        if episode > 0:
            state_np = env.reset()
            state = torch.tensor(state_np, dtype=torch.float32).unsqueeze(0).to(device)
            
        done = False
        total_reward = 0
        
        while not done:
            # Epsilon-greedy action selection
            legal_actions = env.get_legal_actions()
            if np.random.rand() < epsilon:
                action = np.random.choice(legal_actions)
            else:
                with torch.no_grad():
                    q_values_tensor = q_network(state)
                    # Get Q-values for legal actions only
                    legal_q_values = {a: q_values_tensor[0, a].item() for a in legal_actions}
                    action = max(legal_q_values, key=legal_q_values.get)
                
            # Unpack all 5 values from the new Gym API, using '_' for unused values
            next_state_np, reward, done, _, _ = env.step(action)
            total_reward += reward
            
            # Add experience to replay buffer
            replay_buffer.add(state_np, action, reward, next_state_np, done)
            
            state_np = next_state_np
            state = torch.tensor(state_np, dtype=torch.float32).unsqueeze(0).to(device)
            
            # Update main Q-network if enough experiences are in the buffer
            if len(replay_buffer.buffer) > batch_size:
                # Sample a batch from the replay buffer
                states, actions, rewards, next_states, dones = replay_buffer.sample(batch_size)
                
                # Get Q-values for the states and actions from the main network
                q_values_main = q_network(states).gather(1, actions)
                
                # Calculate target Q-values using the target network
                with torch.no_grad():
                    next_q_values_target = target_q_network(next_states).max(1)[0]
                    target_q_values = rewards + gamma * next_q_values_target * (1 - dones)
                
                # Calculate loss and update the network
                loss = loss_fn(q_values_main.squeeze(), target_q_values)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
        # Epsilon decay
        epsilon = max(min_epsilon, epsilon * epsilon_decay)
        
        episode_rewards.append(total_reward)
        
        # Update target network weights
        if episode % target_update_freq == 0:
            target_q_network.load_state_dict(q_network.state_dict())
            
        if (episode + 1) % print_interval == 0:
            avg_reward = np.mean(episode_rewards[-print_interval:])
            print(f"Episode {episode + 1}: Avg Reward = {avg_reward:.4f}, Epsilon = {epsilon:.4f}")
 

    print("Training finished.")
    
    torch.save(q_network.state_dict(), 'dqn_blackjack_model.pth')
    print("Trained DQN model saved to dqn_blackjack_model.pth")
    
    return q_network, episode_rewards
    
def evaluate_dqn_agent(env, q_network, num_episodes=100000):
    wins = 0
    draws = 0
    losses = 0
    total_winnings = 0
    
    # To get betting stats
    total_bets = 0
    num_hands = 0
    
    q_network.eval() # Set the network to evaluation mode
    
    with torch.no_grad():
        for _ in range(num_episodes):
            state_np = env.reset()
            state = torch.tensor(state_np, dtype=torch.float32).unsqueeze(0).to(device)
            done = False
            
            while not done:
                legal_actions = env.get_legal_actions()
                
                # Choose best action from the Q-network (no exploration)
                q_values_tensor = q_network(state)
                # Filter out illegal actions
                legal_q_values = {a: q_values_tensor[0, a].item() for a in legal_actions}
                action = max(legal_q_values, key=legal_q_values.get)
                
                # Track bets
                total_bets += sum(env.current_bets)
                num_hands += len(env.player_hands)

                # Unpack all 5 values from the new Gym API, using '_' for unused values
                state_np, reward, done, _, _ = env.step(action)
                state = torch.tensor(state_np, dtype=torch.float32).unsqueeze(0).to(device)

            total_winnings += reward
            
            if reward > 0:
                wins += 1
            elif reward == 0:
                draws += 1
            else:
                losses += 1
                
    total_games = wins + draws + losses
    avg_winnings = total_winnings / total_games
    avg_bet = total_bets / num_hands if num_hands > 0 else 0
    
    print("\n" + "="*50)
    print(f"Evaluation over {total_games:,} games")
    print("="*50)
    print(f"Win Rate  : {wins / total_games:.2%}")
    print(f"Loss Rate : {losses / total_games:.2%}")
    print(f"Draw Rate : {draws / total_games:.2%}")
    print(f"Average Winnings per Game: €{avg_winnings:.4f}")
    print(f"Average Bet per Hand: €{avg_bet:.2f}")
    
    return {'wins': wins, 'losses': losses, 'draws': draws, 'avg_winnings': avg_winnings, 'avg_bet': avg_bet}

# --------------------------------------
# Plotting Functions
# --------------------------------------

def plot_training_curve(rewards, agent_name, smoothing_window=1000):
    plt.figure(figsize=(12, 6))
    smoothed_rewards = np.convolve(rewards, np.ones(smoothing_window)/smoothing_window, mode='valid')
    plt.plot(smoothed_rewards)
    plt.title(f'{agent_name} Training Curve (Smoothed)')
    plt.xlabel('Episode')
    plt.ylabel('Average Reward')
    plt.grid(True)
    plt.show()

def plot_agent_performance(results_dict, title):
    agents = list(results_dict.keys())
    win_rates = [results_dict[agent]['win_rate'] for agent in agents]
    avg_winnings = [results_dict[agent]['avg_winnings'] for agent in agents]
    
    x = np.arange(len(agents))
    width = 0.35
    
    fig, ax1 = plt.subplots(figsize=(10, 6))
    
    # Plotting Win Rate
    color = 'tab:blue'
    ax1.set_xlabel('Agent')
    ax1.set_ylabel('Win Rate', color=color)
    rects1 = ax1.bar(x - width/2, win_rates, width, label='Win Rate', color=color)
    ax1.tick_params(axis='y', labelcolor=color)
    ax1.set_xticks(x)
    ax1.set_xticklabels(agents)
    ax1.set_ylim(0, 0.55)
    
    # Plotting Average Winnings
    ax2 = ax1.twinx()
    color = 'tab:red'
    ax2.set_ylabel('Average Winnings per Game (€)', color=color)
    rects2 = ax2.bar(x + width/2, avg_winnings, width, label='Avg Winnings', color=color, alpha=0.6)
    ax2.tick_params(axis='y', labelcolor=color)
    
    fig.tight_layout()
    plt.title(title)
    fig.legend(loc='upper left', bbox_to_anchor=(0.1, 0.9))
    plt.show()

# --------------------------------------
# Main Execution
# --------------------------------------

def human_play(env_class, max_bet):
    env = env_class(max_bet=max_bet)
    print("\nStarting Human Play against the dealer.")
    print("Actions: 0=Stick, 1=Hit, 2=Double Down, 3=Split")
    
    initial_bet = None
    while initial_bet is None:
        try:
            bet_input = input(f"Enter your initial bet (1 - {max_bet}): ").strip()
            if bet_input == "":
                initial_bet = 1
            else:
                initial_bet = int(bet_input)
                if not (1 <= initial_bet <= max_bet):
                    raise ValueError
        except ValueError:
            print(f"Invalid bet. Please enter an integer between 1 and {max_bet}.")
            initial_bet = None

    total_winnings = 0
    state = env.reset(initial_bet=initial_bet)
    done = False
    
    while not done:
        env.render()
        legal_actions = env.get_legal_actions()
        print("Legal Actions:", {action.value: action.name for action in [Action(a) for a in legal_actions]})
        
        if not legal_actions:
            print("No legal actions available. Hand must be completed.")
            break

        try:
            action_input = int(input("Choose your action: "))
            if action_input not in legal_actions:
                print("Invalid action. Please choose from legal actions.")
                continue
            
            state, reward, done = env.step(action_input)
            
            if done:
                env.render()
                print(f"Game finished. Reward: {reward}")
                total_winnings += reward
                
        except ValueError:
            print("Invalid input. Please enter a number.")
            continue
            
    print(f"\nRound ended. Your winnings this round: {total_winnings}")
    return total_winnings

def main():
    score = 0
    MAX_BET = 15
    NUM_DECKS = 4
    
    # Agents' Q-tables/networks
    Q_basic = None
    Q_count = None
    q_network_dqn = None
    
    # Environments
    env_basic = BlackjackEnv(max_bet=MAX_BET, num_decks=NUM_DECKS)
    env_count = BlackjackEnvCounting(max_bet=MAX_BET, num_decks=NUM_DECKS)
    env_drl = BlackjackEnvAdvCountingDRL(max_bet=MAX_BET, num_decks=NUM_DECKS)
    
    results = {}

    while True:
        print("\n--- Main Menu ---")
        print("1. Train Basic Agent (Tabular Q-Learning)")
        print("2. Evaluate Basic Agent")
        print("3. Train Counting Agent (Tabular Q-Learning)")
        print("4. Evaluate Counting Agent")
        print("5. Train Advanced DRL Agent (PyTorch DQN)")
        print("6. Evaluate Advanced DRL Agent")
        print("7. Verify DRL Agent's Policy") 
        print("8. Plot Performance Comparison") 
        print("9. Watch a Trained Agent Play") 
        print("10. Play as Human") 
        print("11. Exit") 
        choice = input("Choose an option: ").strip()

        if choice == '1':
            print("Training basic agent...")
            Q_basic, rewards_basic = train_q_learning(env_basic, num_episodes=1000000)
            plot_training_curve(rewards_basic, "Basic Agent (Q-Learning)")
            print("Training complete.")
        
        elif choice == '2':
            if Q_basic is None:
                print("Please train the basic agent first (option 1).")
                continue
            print("Evaluating basic agent...")
            eval_results = evaluate_agent(env_basic, Q_basic, num_episodes=100000)
            results['Basic Agent'] = {'win_rate': eval_results['wins'] / 100000, 'avg_winnings': eval_results['avg_winnings']}
            
        elif choice == '3':
            print("Training simple counting agent...")
            Q_count, rewards_count = train_q_learning(env_count, num_episodes=1000000)
            plot_training_curve(rewards_count, "Simple Counting Agent (Q-Learning)")
            print("Training complete.")
        
        elif choice == '4':
            if Q_count is None:
                print("Please train the counting agent first (option 3).")
                continue
            print("Evaluating simple counting agent...")
            eval_results = evaluate_agent(env_count, Q_count, num_episodes=100000)
            results['Counting Agent'] = {'win_rate': eval_results['wins'] / 100000, 'avg_winnings': eval_results['avg_winnings']}

        elif choice == '5':
            print("Training advanced DRL agent (DQN)...")
            q_network_dqn, rewards_dqn = train_dqn_agent(env_drl, num_episodes=500000, print_interval=10000)
            plot_training_curve(rewards_dqn, "Advanced DRL Agent (DQN)")
            print("Training complete.")
            
        elif choice == '6':
            if q_network_dqn is None:
                print("Please train the DRL agent first (option 5).")
                continue
            print("Evaluating advanced DRL agent...")
            eval_results = evaluate_dqn_agent(env_drl, q_network_dqn, num_episodes=100000)
            results['DRL Agent'] = {'win_rate': eval_results['wins'] / 100000, 'avg_winnings': eval_results['avg_winnings']}

        elif choice == '7': 
            if q_network_dqn is None:
                print("Please train the DRL agent first (option 5).")
                continue
            
            # Run the verification logic
            verify_agent_policy(q_network_dqn, env_drl)
            
        elif choice == '8': 
            if not results:
                print("Please train and evaluate at least one agent first.")
                continue
            plot_agent_performance(results, "Agent Performance Comparison")
            
        elif choice == '9': 
            print("\nWhich agent do you want to watch?")
            agent_choice = input("Enter 'basic', 'counting', or 'drl': ").strip().lower()
            
            if agent_choice == 'basic' and Q_basic is not None:
                env = BlackjackEnv(max_bet=MAX_BET, num_decks=NUM_DECKS)
                agent_model = Q_basic
                is_dqn = False
            elif agent_choice == 'counting' and Q_count is not None:
                env = BlackjackEnvCounting(max_bet=MAX_BET, num_decks=NUM_DECKS)
                agent_model = Q_count
                is_dqn = False
            elif agent_choice == 'drl' and q_network_dqn is not None:
                env = BlackjackEnvAdvCountingDRL(max_bet=MAX_BET, num_decks=NUM_DECKS)
                agent_model = q_network_dqn
                is_dqn = True
            else:
                print("Agent not trained or invalid choice.")
                continue
            
            print(f"\nWatching {agent_choice} agent play for 10 games...")
            for _ in range(10):
                state = env.reset()
                done = False
                while not done:
                    env.render()
                    legal_actions = env.get_legal_actions()
                    
                    if is_dqn:
                        agent_model.eval()
                        with torch.no_grad():
                            state_tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
                            q_values_tensor = agent_model(state_tensor)
                            legal_q_values = {a: q_values_tensor[0, a].item() for a in legal_actions}
                            action = max(legal_q_values, key=legal_q_values.get)
                    else: # Tabular
                        if state in agent_model:
                            q_values_for_state = agent_model[state]
                            legal_q_values = {a: q_values_for_state[a] for a in legal_actions}
                            action = max(legal_q_values, key=legal_q_values.get)
                        else:
                            action = np.random.choice(legal_actions) # Fallback to random
                    
                    print(f"Agent's choice: {action_to_text(action)}")
                    
                    state, reward, done = env.step(action)[:3] 
                    
                    if done:
                        env.render()
                        print(f"Game finished. Reward: {reward}\n")
                        
        elif choice == '10': 
            result = human_play(BlackjackEnvAdvCountingDRL, MAX_BET)
            score += result
            print("Current score:", score)

        elif choice == '11': 
            print("Thank you for playing!")
            break
        else:
            print("Invalid choice")

if __name__ == '__main__':
 
   main()