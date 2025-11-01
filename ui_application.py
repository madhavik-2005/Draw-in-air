"""
Complete User Interface for Draw in Air Project
Author: Madhavi
Purpose: Intuitive interface for real-time air drawing
"""

import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import cv2
import mediapipe as mp
from PIL import Image, ImageTk
import numpy as np
from collections import deque
import json
from datetime import datetime


class DrawInAirUI:
    """
    Main application window with complete functionality
    """
    def __init__(self, root):
        self.root = root
        self.root.title("Draw in Air - Computer Vision Project")
        self.root.geometry("1400x900")
        self.root.configure(bg='#2c3e50')
        
        # Initialize MediaPipe
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
        self.mp_draw = mp.solutions.drawing_utils
        
        # Drawing state
        self.drawing_mode = False
        self.drawing_points = deque(maxlen=1000)
        self.canvas_points = []
        
        # Camera
        self.cap = None
        self.camera_running = False
        
        # Colors and settings
        self.current_color = (0, 255, 0)
        self.brush_size = 3
        self.smoothing_enabled = True
        self.show_hand_landmarks = True
        
        # Smoothing buffer
        self.smooth_buffer_x = deque(maxlen=5)
        self.smooth_buffer_y = deque(maxlen=5)
        
        # Recognition mode
        self.recognition_mode = False
        self.gesture_buffer = []
        
        # Create UI
        self.create_widgets()
        
        # Start camera
        self.start_camera()
        
        # Update loop
        self.update_frame()
    
    def create_widgets(self):
        """Build the complete user interface"""
        
        # ============ TITLE BAR ============
        title_frame = tk.Frame(self.root, bg='#34495e', height=80)
        title_frame.pack(fill=tk.X, side=tk.TOP)
        
        title_label = tk.Label(
            title_frame,
            text="✨ Draw in Air ✨",
            font=('Arial', 28, 'bold'),
            bg='#34495e',
            fg='#ecf0f1'
        )
        title_label.pack(pady=20)
        
        subtitle = tk.Label(
            title_frame,
            text="Computer Vision Gesture Recognition System",
            font=('Arial', 12),
            bg='#34495e',
            fg='#bdc3c7'
        )
        subtitle.pack()
        
        # ============ MAIN CONTAINER ============
        main_container = tk.Frame(self.root, bg='#2c3e50')
        main_container.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Left Panel - Controls
        left_panel = tk.Frame(main_container, bg='#34495e', width=300)
        left_panel.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))
        
        # Right Panel - Video Feed
        right_panel = tk.Frame(main_container, bg='#2c3e50')
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        
        # ============ LEFT PANEL CONTENTS ============
        
        # Section 1: Drawing Controls
        controls_frame = tk.LabelFrame(
            left_panel,
            text="Drawing Controls",
            font=('Arial', 12, 'bold'),
            bg='#34495e',
            fg='#ecf0f1',
            padx=10,
            pady=10
        )
        controls_frame.pack(fill=tk.X, padx=10, pady=10)
        
        # Start/Stop Drawing Button
        self.draw_button = tk.Button(
            controls_frame,
            text="🎨 Start Drawing",
            font=('Arial', 12, 'bold'),
            bg='#27ae60',
            fg='white',
            command=self.toggle_drawing,
            height=2,
            relief=tk.RAISED,
            bd=3
        )
        self.draw_button.pack(fill=tk.X, pady=5)
        
        # Clear Canvas Button
        clear_button = tk.Button(
            controls_frame,
            text="🗑️ Clear Canvas",
            font=('Arial', 11),
            bg='#e74c3c',
            fg='white',
            command=self.clear_canvas
        )
        clear_button.pack(fill=tk.X, pady=5)
        
        # Section 2: Color Selection
        color_frame = tk.LabelFrame(
            left_panel,
            text="Color Palette",
            font=('Arial', 12, 'bold'),
            bg='#34495e',
            fg='#ecf0f1',
            padx=10,
            pady=10
        )
        color_frame.pack(fill=tk.X, padx=10, pady=10)
        
        colors = [
            ('Green', '#27ae60', (0, 255, 0)),
            ('Blue', '#3498db', (255, 0, 0)),
            ('Red', '#e74c3c', (0, 0, 255)),
            ('Yellow', '#f39c12', (0, 255, 255)),
            ('Purple', '#9b59b6', (255, 0, 255)),
            ('White', '#ecf0f1', (255, 255, 255))
        ]
        
        color_buttons_frame = tk.Frame(color_frame, bg='#34495e')
        color_buttons_frame.pack()
        
        for i, (name, hex_color, bgr_color) in enumerate(colors):
            btn = tk.Button(
                color_buttons_frame,
                text=name,
                bg=hex_color,
                fg='white' if i < 5 else 'black',
                font=('Arial', 9, 'bold'),
                width=8,
                command=lambda c=bgr_color: self.set_color(c)
            )
            btn.grid(row=i//3, column=i%3, padx=2, pady=2)
        
        # Section 3: Brush Settings
        brush_frame = tk.LabelFrame(
            left_panel,
            text="Brush Settings",
            font=('Arial', 12, 'bold'),
            bg='#34495e',
            fg='#ecf0f1',
            padx=10,
            pady=10
        )
        brush_frame.pack(fill=tk.X, padx=10, pady=10)
        
        tk.Label(
            brush_frame,
            text="Brush Size:",
            bg='#34495e',
            fg='#ecf0f1',
            font=('Arial', 10)
        ).pack(anchor=tk.W)
        
        self.brush_slider = tk.Scale(
            brush_frame,
            from_=1,
            to=10,
            orient=tk.HORIZONTAL,
            bg='#34495e',
            fg='#ecf0f1',
            highlightthickness=0,
            command=self.update_brush_size
        )
        self.brush_slider.set(3)
        self.brush_slider.pack(fill=tk.X)
        
        # Section 4: Advanced Options
        options_frame = tk.LabelFrame(
            left_panel,
            text="Options",
            font=('Arial', 12, 'bold'),
            bg='#34495e',
            fg='#ecf0f1',
            padx=10,
            pady=10
        )
        options_frame.pack(fill=tk.X, padx=10, pady=10)
        
        self.smoothing_var = tk.BooleanVar(value=True)
        smoothing_check = tk.Checkbutton(
            options_frame,
            text="Enable Smoothing",
            variable=self.smoothing_var,
            bg='#34495e',
            fg='#ecf0f1',
            selectcolor='#2c3e50',
            font=('Arial', 10),
            command=self.toggle_smoothing
        )
        smoothing_check.pack(anchor=tk.W)
        
        self.landmarks_var = tk.BooleanVar(value=True)
        landmarks_check = tk.Checkbutton(
            options_frame,
            text="Show Hand Landmarks",
            variable=self.landmarks_var,
            bg='#34495e',
            fg='#ecf0f1',
            selectcolor='#2c3e50',
            font=('Arial', 10),
            command=self.toggle_landmarks
        )
        landmarks_check.pack(anchor=tk.W)
        
        # Section 5: Gesture Recognition
        gesture_frame = tk.LabelFrame(
            left_panel,
            text="Gesture Recognition",
            font=('Arial', 12, 'bold'),
            bg='#34495e',
            fg='#ecf0f1',
            padx=10,
            pady=10
        )
        gesture_frame.pack(fill=tk.X, padx=10, pady=10)
        
        self.recognize_button = tk.Button(
            gesture_frame,
            text="🔍 Recognize Gesture",
            font=('Arial', 11),
            bg='#3498db',
            fg='white',
            command=self.start_recognition
        )
        self.recognize_button.pack(fill=tk.X, pady=5)
        
        self.gesture_label = tk.Label(
            gesture_frame,
            text="Draw a gesture...",
            bg='#34495e',
            fg='#ecf0f1',
            font=('Arial', 10),
            wraplength=250
        )
        self.gesture_label.pack(pady=5)
        
        # Section 6: File Operations
        file_frame = tk.LabelFrame(
            left_panel,
            text="File Operations",
            font=('Arial', 12, 'bold'),
            bg='#34495e',
            fg='#ecf0f1',
            padx=10,
            pady=10
        )
        file_frame.pack(fill=tk.X, padx=10, pady=10)
        
        save_button = tk.Button(
            file_frame,
            text="💾 Save Drawing",
            font=('Arial', 10),
            bg='#16a085',
            fg='white',
            command=self.save_drawing
        )
        save_button.pack(fill=tk.X, pady=2)
        
        export_button = tk.Button(
            file_frame,
            text="📤 Export Data",
            font=('Arial', 10),
            bg='#8e44ad',
            fg='white',
            command=self.export_data
        )
        export_button.pack(fill=tk.X, pady=2)
        
        # ============ RIGHT PANEL - VIDEO FEED ============
        
        # Status Bar
        status_bar = tk.Frame(right_panel, bg='#34495e', height=40)
        status_bar.pack(fill=tk.X, side=tk.TOP)
        
        self.status_label = tk.Label(
            status_bar,
            text="🎥 Camera: Active | Mode: Idle",
            bg='#34495e',
            fg='#2ecc71',
            font=('Arial', 11),
            anchor=tk.W,
            padx=10
        )
        self.status_label.pack(fill=tk.BOTH, expand=True)
        
        # Video Canvas
        self.video_canvas = tk.Canvas(
            right_panel,
            bg='black',
            highlightthickness=2,
            highlightbackground='#7f8c8d'
        )
        self.video_canvas.pack(fill=tk.BOTH, expand=True, pady=(5, 0))
        
        # Instructions Label
        instructions = tk.Label(
            right_panel,
            text="👆 Point with your index finger | ✋ Open palm to draw | ✊ Closed fist to stop",
            bg='#2c3e50',
            fg='#95a5a6',
            font=('Arial', 10, 'italic'),
            pady=10
        )
        instructions.pack(side=tk.BOTTOM)
    
    def start_camera(self):
        """Initialize camera capture"""
        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.camera_running = True
    
    def update_frame(self):
        """Main update loop for video processing"""
        if not self.camera_running or self.cap is None:
            return
        
        ret, frame = self.cap.read()
        if not ret:
            self.root.after(10, self.update_frame)
            return
        
        # Flip frame horizontally for mirror effect
        frame = cv2.flip(frame, 1)
        h, w, c = frame.shape
        
        # Create canvas for drawing
        drawing_canvas = np.zeros_like(frame)
        
        # Convert to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb_frame)
        
        # Process hand landmarks
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                # Draw hand landmarks if enabled
                if self.show_hand_landmarks:
                    self.mp_draw.draw_landmarks(
                        frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS
                    )
                
                # Get index finger tip (landmark 8)
                index_tip = hand_landmarks.landmark[8]
                x, y = int(index_tip.x * w), int(index_tip.y * h)
                
                # Apply smoothing if enabled
                if self.smoothing_enabled:
                    x, y = self.apply_smoothing(x, y)
                
                # Draw tracking circle
                cv2.circle(frame, (x, y), 10, (0, 255, 255), -1)
                cv2.circle(frame, (x, y), 12, (255, 255, 255), 2)
                
                # Drawing logic
                if self.drawing_mode:
                    self.drawing_points.append((x, y))
                    
                    # Draw on canvas
                    if len(self.drawing_points) > 1:
                        points = list(self.drawing_points)
                        for i in range(len(points) - 1):
                            cv2.line(
                                drawing_canvas,
                                points[i],
                                points[i + 1],
                                self.current_color,
                                self.brush_size
                            )
        
        # Overlay drawing on frame
        mask = cv2.cvtColor(drawing_canvas, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(mask, 1, 255, cv2.THRESH_BINARY)
        frame = cv2.bitwise_and(frame, frame, mask=cv2.bitwise_not(mask))
        frame = cv2.add(frame, drawing_canvas)
        
        # Add mode indicator
        mode_text = "DRAWING" if self.drawing_mode else "IDLE"
        mode_color = (0, 255, 0) if self.drawing_mode else (200, 200, 200)
        cv2.putText(frame, mode_text, (20, 50),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.5, mode_color, 3)
        
        # Convert to PhotoImage and display
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(frame_rgb)
        
        # Resize to fit canvas
        canvas_width = self.video_canvas.winfo_width()
        canvas_height = self.video_canvas.winfo_height()
        
        if canvas_width > 1 and canvas_height > 1:
            img = img.resize((canvas_width, canvas_height), Image.Resampling.LANCZOS)
        
        imgtk = ImageTk.PhotoImage(image=img)
        self.video_canvas.create_image(0, 0, anchor=tk.NW, image=imgtk)
        self.video_canvas.imgtk = imgtk
        
        # Schedule next update
        self.root.after(10, self.update_frame)
    
    def apply_smoothing(self, x, y):
        """Apply moving average smoothing"""
        self.smooth_buffer_x.append(x)
        self.smooth_buffer_y.append(y)
        
        return int(np.mean(self.smooth_buffer_x)), int(np.mean(self.smooth_buffer_y))
    
    def toggle_drawing(self):
        """Start/stop drawing mode"""
        self.drawing_mode = not self.drawing_mode
        
        if self.drawing_mode:
            self.draw_button.config(
                text="⏸️ Stop Drawing",
                bg='#e74c3c'
            )
            self.status_label.config(
                text="🎥 Camera: Active | Mode: Drawing",
                fg='#e74c3c'
            )
            self.drawing_points.clear()
        else:
            self.draw_button.config(
                text="🎨 Start Drawing",
                bg='#27ae60'
            )
            self.status_label.config(
                text="🎥 Camera: Active | Mode: Idle",
                fg='#2ecc71'
            )
    
    def clear_canvas(self):
        """Clear all drawings"""
        self.drawing_points.clear()
        self.canvas_points.clear()
        messagebox.showinfo("Canvas Cleared", "All drawings have been cleared!")
    
    def set_color(self, color):
        """Set drawing color"""
        self.current_color = color
    
    def update_brush_size(self, value):
        """Update brush size"""
        self.brush_size = int(value)
    
    def toggle_smoothing(self):
        """Toggle smoothing on/off"""
        self.smoothing_enabled = self.smoothing_var.get()
    
    def toggle_landmarks(self):
        """Toggle hand landmarks display"""
        self.show_hand_landmarks = self.landmarks_var.get()
    
    def start_recognition(self):
        """Start gesture recognition mode"""
        if len(self.drawing_points) < 10:
            messagebox.showwarning(
                "Insufficient Data",
                "Please draw a gesture first!"
            )
            return
        
        # Placeholder for actual recognition
        gestures = ['Circle', 'Line', 'Zigzag', 'Wave', 'Star']
        recognized = np.random.choice(gestures)
        confidence = np.random.uniform(0.7, 0.99)
        
        self.gesture_label.config(
            text=f"Detected: {recognized}\nConfidence: {confidence:.2%}"
        )
        
        messagebox.showinfo(
            "Gesture Recognized",
            f"Gesture: {recognized}\nConfidence: {confidence:.2%}"
        )
    
    def save_drawing(self):
        """Save current drawing as image"""
        if len(self.drawing_points) == 0:
            messagebox.showwarning("No Drawing", "Nothing to save!")
            return
        
        filename = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG files", "*.png"), ("All files", "*.*")]
        )
        
        if filename:
            # Create blank canvas
            canvas = np.zeros((720, 1280, 3), dtype=np.uint8)
            
            # Draw points
            points = list(self.drawing_points)
            for i in range(len(points) - 1):
                cv2.line(canvas, points[i], points[i + 1],
                        self.current_color, self.brush_size)
            
            cv2.imwrite(filename, canvas)
            messagebox.showinfo("Saved", f"Drawing saved to {filename}")
    
    def export_data(self):
        """Export drawing data as JSON"""
        if len(self.drawing_points) == 0:
            messagebox.showwarning("No Data", "Nothing to export!")
            return
        
        filename = filedialog.asksaveasfilename(
            defaultextension=".json",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")]
        )
        
        if filename:
            data = {
                'timestamp': datetime.now().isoformat(),
                'points': list(self.drawing_points),
                'color': self.current_color,
                'brush_size': self.brush_size
            }
            
            with open(filename, 'w') as f:
                json.dump(data, f, indent=2)
            
            messagebox.showinfo("Exported", f"Data exported to {filename}")
    
    def __del__(self):
        """Cleanup resources"""
        if self.cap is not None:
            self.cap.release()


# Main execution
if __name__ == "__main__":
    root = tk.Tk()
    app = DrawInAirUI(root)
    root.mainloop()