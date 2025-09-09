import tkinter as tk
from tkinter import messagebox
import customtkinter as ctk
import cv2
import mediapipe as mp
import threading
import numpy as np
from PIL import Image, ImageTk
import time

class PersonTrackerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Person Tracker")
        self.root.geometry("1000x800")
        ctk.set_appearance_mode("System")
        ctk.set_default_color_theme("blue")

        self.main_frame = ctk.CTkFrame(self.root, corner_radius=10)
        self.main_frame.pack(pady=20, padx=20, fill="both", expand=True)

        self.credits_label = ctk.CTkLabel(self.main_frame, text="Created by GabeProInc, September 08, 2025", font=("Helvetica", 12, "italic"), text_color="gray")
        self.credits_label.pack(pady=(0, 10))

        self.title_label = ctk.CTkLabel(self.main_frame, text="Person Movement Tracker", font=("Helvetica", 18))
        self.title_label.pack(pady=10)

        self.start_button = ctk.CTkButton(self.main_frame, text="Start Camera", command=self.start_tracking, height=40, font=("Helvetica", 14), corner_radius=8)
        self.start_button.pack(pady=5)

        self.stop_button = ctk.CTkButton(self.main_frame, text="Stop Camera", command=self.stop_tracking, height=40, font=("Helvetica", 14), corner_radius=8, state="disabled")
        self.stop_button.pack(pady=5)

        self.capture_button = ctk.CTkButton(self.main_frame, text="Capture Pose", command=self.capture_pose, height=40, font=("Helvetica", 14), corner_radius=8, state="disabled")
        self.capture_button.pack(pady=5)

        self.status_label = ctk.CTkLabel(self.main_frame, text="Ready to start tracking! 👋", font=("Helvetica", 12), text_color="gray")
        self.status_label.pack(pady=5)

        self.video_label = ctk.CTkLabel(self.main_frame, text="", width=800, height=500)
        self.video_label.pack(pady=10)

        self.tab_view = ctk.CTkTabview(self.main_frame, height=200, corner_radius=10)
        self.tab_view.pack(pady=10, fill="x")
        self.tab_view.add("Tracking Info")
        self.tab_view.add("Stats")
        self.tab_view.add("Fun Mode")

        self.info_text = ctk.CTkTextbox(self.tab_view.tab("Tracking Info"), height=150, font=("Helvetica", 12), wrap="word")
        self.info_text.pack(pady=10, padx=10, fill="both", expand=True)
        self.info_text.configure(state="disabled")

        self.stats_text = ctk.CTkTextbox(self.tab_view.tab("Stats"), height=150, font=("Helvetica", 12), wrap="word")
        self.stats_text.pack(pady=10, padx=10, fill="both", expand=True)
        self.stats_text.configure(state="disabled")

        self.fun_text = ctk.CTkTextbox(self.tab_view.tab("Fun Mode"), height=150, font=("Helvetica", 12), wrap="word")
        self.fun_text.pack(pady=10, padx=10, fill="both", expand=True)
        self.fun_text.configure(state="disabled")
        self.fun_text.insert(tk.END, "Welcome to Fun Mode! Move around and see encouraging messages. Try striking a pose! 🕺💃\n")

        self.cap = None
        self.tracking = False
        self.mp_pose = mp.solutions.pose
        self.pose = None
        self.mp_draw = mp.solutions.drawing_utils
        self.frame_count = 0
        self.detection_count = 0
        self.prev_nose_pos = None
        self.total_distance = 0.0
        self.start_time = None
        self.captured_frame = None

    def start_tracking(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            self.show_error("E001", "Could not open camera. Make sure it's connected and not in use.")
            return
        self.tracking = True
        self.start_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        self.capture_button.configure(state="normal")
        self.status_label.configure(text="Tracking person movement... Keep moving! 🚀", text_color="blue")
        self.clear_texts()
        self.info_text.configure(state="normal")
        self.info_text.insert(tk.END, "Tracking started. Detecting and tracking human pose in real-time.\n")
        self.info_text.configure(state="disabled")
        self.reset_stats()
        self.thread = threading.Thread(target=self.update_frame, daemon=True)
        self.thread.start()

    def stop_tracking(self):
        self.tracking = False
        self.start_button.configure(state="normal")
        self.stop_button.configure(state="disabled")
        self.capture_button.configure(state="disabled")
        self.status_label.configure(text="Camera stopped. Great session! 🎉", text_color="green")
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        if self.pose is not None:
            self.pose.close()
            self.pose = None
        self.info_text.configure(state="normal")
        self.info_text.insert(tk.END, "\nTracking stopped.\n")
        self.info_text.configure(state="disabled")
        self.update_stats_display()

    def capture_pose(self):
        if self.captured_frame is not None:
            self.video_label.configure(image=self.captured_frame)
            self.status_label.configure(text="Pose captured! Check it out! 📸", text_color="orange")
        else:
            self.show_error("E004", "No pose to capture. Start tracking first.")

    def update_frame(self):
        self.pose = self.mp_pose.Pose(static_image_mode=False, min_detection_confidence=0.5, min_tracking_confidence=0.5)
        self.start_time = time.time()
        while self.tracking:
            ret, frame = self.cap.read()
            if not ret:
                self.root.after(0, lambda: self.show_error("E002", "Failed to grab frame from camera."))
                break
            self.frame_count += 1
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.pose.process(frame_rgb)
            annotated_frame = frame.copy()
            if results.pose_landmarks:
                self.mp_draw.draw_landmarks(annotated_frame, results.pose_landmarks, self.mp_pose.POSE_CONNECTIONS)
                self.detection_count += 1
                nose_landmark = results.pose_landmarks.landmark[self.mp_pose.PoseLandmark.NOSE]
                nose_pos = (int(nose_landmark.x * frame.shape[1]), int(nose_landmark.y * frame.shape[0]))
                if self.prev_nose_pos is not None:
                    distance = np.sqrt((nose_pos[0] - self.prev_nose_pos[0])**2 + (nose_pos[1] - self.prev_nose_pos[1])**2)
                    self.total_distance += distance
                self.prev_nose_pos = nose_pos
                confidence = nose_landmark.visibility
                self.root.after(0, lambda c=confidence: self.update_info(f"Person detected! Confidence: {c:.2f} | Landmarks: 33 | Moved: {distance if 'distance' in locals() else 0:.1f}px\n"))
                self.root.after(0, lambda: self.add_fun_message("Awesome pose! Keep it up! 🌟"))
            else:
                self.root.after(0, lambda: self.update_info("Looking for person... Move into view! 🔍\n"))
                self.root.after(0, lambda: self.add_fun_message("Come on, show yourself! 😄"))
            annotated_rgb = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
            frame_pil = Image.fromarray(annotated_rgb)
            frame_tk = ImageTk.PhotoImage(frame_pil)
            self.root.after(0, lambda ft=frame_tk: self.video_label.configure(image=ft))
            self.root.after(0, lambda ft=frame_tk: setattr(self.video_label, 'image', ft))
            self.captured_frame = frame_tk
            time.sleep(0.03)
        if self.pose is not None:
            self.pose.close()
            self.pose = None

    def update_info(self, message):
        self.info_text.configure(state="normal")
        self.info_text.insert(tk.END, message)
        self.info_text.configure(state="disabled")
        self.info_text.see(tk.END)

    def add_fun_message(self, message):
        self.fun_text.configure(state="normal")
        self.fun_text.insert(tk.END, f"{message}\n")
        self.fun_text.configure(state="disabled")
        self.fun_text.see(tk.END)

    def reset_stats(self):
        self.frame_count = 0
        self.detection_count = 0
        self.prev_nose_pos = None
        self.total_distance = 0.0
        self.start_time = time.time()

    def update_stats_display(self):
        if self.start_time:
            duration = time.time() - self.start_time
            detection_rate = (self.detection_count / self.frame_count * 100) if self.frame_count > 0 else 0
            avg_speed = self.total_distance / duration if duration > 0 else 0
            stats = f"Session Stats:\nFrames Processed: {self.frame_count}\nDetections: {self.detection_count}\nDetection Rate: {detection_rate:.1f}%\nTotal Movement: {self.total_distance:.1f}px\nAvg Speed: {avg_speed:.1f}px/s\n"
            self.stats_text.configure(state="normal")
            self.stats_text.delete(1.0, tk.END)
            self.stats_text.insert(tk.END, stats)
            self.stats_text.configure(state="disabled")

    def clear_texts(self):
        for text_widget in [self.info_text, self.stats_text, self.fun_text]:
            text_widget.configure(state="normal")
            text_widget.delete(1.0, tk.END)
            text_widget.configure(state="disabled")

    def show_error(self, code, message):
        messagebox.showerror("Error", f"Error {code}: {message}")

if __name__ == "__main__":
    ctk.set_appearance_mode("System")
    root = ctk.CTk()
    app = PersonTrackerApp(root)
    root.mainloop()
