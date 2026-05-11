import json
import hashlib
import os
from datetime import datetime

class UserAuth:
    def __init__(self, users_file='data/users.json', activity_file='data/user_activity.json'):
        self.users_file = users_file
        self.activity_file = activity_file
        self._ensure_file_exists()
    
    def _ensure_file_exists(self):
        """Create users and activity files if they don't exist."""
        os.makedirs(os.path.dirname(self.users_file), exist_ok=True)
        if not os.path.exists(self.users_file):
            with open(self.users_file, 'w') as f:
                json.dump({}, f)
        if not os.path.exists(self.activity_file):
            with open(self.activity_file, 'w') as f:
                json.dump([], f)
    
    def _hash_password(self, password):
        """Hash password using SHA-256."""
        return hashlib.sha256(password.encode()).hexdigest()
    
    def _load_users(self):
        """Load users from file."""
        try:
            with open(self.users_file, 'r') as f:
                return json.load(f)
        except:
            return {}
    
    def _save_users(self, users):
        """Save users to file."""
        with open(self.users_file, 'w') as f:
            json.dump(users, f, indent=2)
    
    def _load_activity(self):
        """Load activity log from file."""
        try:
            with open(self.activity_file, 'r') as f:
                return json.load(f)
        except:
            return []
    
    def _save_activity(self, activity_log):
        """Save activity log to file."""
        with open(self.activity_file, 'w') as f:
            json.dump(activity_log, f, indent=2)
    
    def log_activity(self, username, activity_type, details=None):
        """Log user activity."""
        activity_log = self._load_activity()
        activity_log.append({
            'username': username,
            'activity_type': activity_type,
            'details': details or {},
            'timestamp': datetime.now().isoformat()
        })
        self._save_activity(activity_log)
    
    def get_user_activity(self, username, limit=50):
        """Get recent activity for a user."""
        activity_log = self._load_activity()
        user_activities = [a for a in activity_log if a['username'] == username]
        return user_activities[-limit:]  # Return last N activities
    
    def register_user(self, username, password, email=''):
        """Register a new user."""
        users = self._load_users()
        
        if username in users:
            return False, "Username already exists"
        
        users[username] = {
            'password': self._hash_password(password),
            'email': email,
            'created_at': datetime.now().isoformat(),
            'last_login': None
        }
        
        self._save_users(users)
        self.log_activity(username, 'user_registered', {'email': email})
        return True, "User registered successfully"
    
    def authenticate(self, username, password):
        """Authenticate user."""
        users = self._load_users()
        
        if username not in users:
            return False, "User not found"
        
        if users[username]['password'] != self._hash_password(password):
            self.log_activity(username, 'login_failed', {'reason': 'invalid_password'})
            return False, "Invalid password"
        
        # Update last login
        users[username]['last_login'] = datetime.now().isoformat()
        self._save_users(users)
        self.log_activity(username, 'login_success')
        
        return True, "Login successful"
    
    def get_user_info(self, username):
        """Get user information."""
        users = self._load_users()
        if username in users:
            user_data = users[username].copy()
            user_data.pop('password', None)  # Don't return password
            return user_data
        return None
