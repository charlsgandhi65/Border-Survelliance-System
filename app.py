import hashlib
import os
import sqlite3
import time
import uuid
from collections import defaultdict, deque
from datetime import datetime, timezone
from functools import wraps
from threading import Lock
from typing import Optional, Tuple

import bcrypt
from PIL import Image, UnidentifiedImageError
from flask import Flask, jsonify, redirect, render_template, request, send_from_directory, session, url_for
from werkzeug.utils import secure_filename

from geo_utils import get_geo_info
from predict import predict_image
from OCR.ocr import extract_text
from Landmark.landmark import detect_landmark
from Scene.scene import infer_scene


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
DATABASE_PATH = os.path.join(BASE_DIR, "surveillance.db")
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp"}
ALLOWED_IMAGE_FORMATS = {"JPEG", "JPG", "PNG", "WEBP"}
MAX_IMAGE_BYTES = int(os.environ.get("MAX_IMAGE_BYTES", str(10 * 1024 * 1024)))
MAX_IMAGE_PIXELS = int(os.environ.get("MAX_IMAGE_PIXELS", str(25_000_000)))
MAX_UPLOADS_PER_MINUTE = int(os.environ.get("MAX_UPLOADS_PER_MINUTE", "5"))

UPLOAD_REQUEST_HISTORY = defaultdict(deque)
UPLOAD_RATE_LOCK = Lock()


app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024
app.config["SECRET_KEY"] = os.environ.get("FLASK_SECRET_KEY", "change-this-in-production")


def ensure_upload_folder() -> None:
	os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)


def get_db_connection() -> sqlite3.Connection:
	connection = sqlite3.connect(DATABASE_PATH)
	return connection


def expects_json_response() -> bool:
	accept_header = (request.headers.get("Accept") or "").lower()
	content_type = (request.headers.get("Content-Type") or "").lower()
	return request.is_json or "application/json" in accept_header or "application/json" in content_type


@app.context_processor
def inject_system_alert() -> dict:
	connection = get_db_connection()
	cursor = connection.cursor()
	cursor.execute(
		"""
		SELECT user, prediction, confidence, timestamp
		FROM logs
		WHERE threat_level = 'HIGH'
		ORDER BY id DESC
		LIMIT 1
		"""
	)
	row = cursor.fetchone()
	connection.close()

	if row is None:
		return {"system_alert": None}

	confidence_value = round(float(row[2]) * 100, 2) if float(row[2]) <= 1 else round(float(row[2]), 2)
	return {
		"system_alert": {
			"type": "HIGH",
			"user": row[0],
			"prediction": row[1],
			"confidence": confidence_value,
			"timestamp": row[3],
		},
	}


def init_db() -> None:
	connection = get_db_connection()
	cursor = connection.cursor()
	cursor.execute(
		"""
		CREATE TABLE IF NOT EXISTS users(
			id INTEGER PRIMARY KEY AUTOINCREMENT,
			username TEXT UNIQUE NOT NULL,
			password_hash TEXT NOT NULL,
			role TEXT NOT NULL
		)
		"""
	)

	# Ensure default role accounts always exist.
	default_admin_username = os.environ.get("DEFAULT_ADMIN_USERNAME", "admin")
	default_admin_password = os.environ.get("DEFAULT_ADMIN_PASSWORD", "admin123")
	default_operator_username = os.environ.get("DEFAULT_OPERATOR_USERNAME", "operator")
	default_operator_password = os.environ.get("DEFAULT_OPERATOR_PASSWORD", "operator123")

	default_accounts = [
		(default_admin_username, default_admin_password, "admin"),
		(default_operator_username, default_operator_password, "operator"),
	]

	for username, password, role in default_accounts:
		cursor.execute("SELECT id FROM users WHERE username = ?", (username,))
		if cursor.fetchone() is None:
			password_hash = bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")
			cursor.execute(
				"INSERT INTO users (username, password_hash, role) VALUES (?, ?, ?)",
				(username, password_hash, role),
			)

	cursor.execute(
		"""
		CREATE TABLE IF NOT EXISTS logs(
			id INTEGER PRIMARY KEY AUTOINCREMENT,
			user TEXT,
			timestamp TEXT,
			image_hash TEXT,
			prediction TEXT,
			confidence REAL,
			threat_level TEXT,
			distance_from_border REAL,
			nearest_country TEXT,
			latitude REAL,
			longitude REAL
		)
		"""
	)

	# Backfill columns for existing databases (no-op if already present).
	try:
		cursor.execute("ALTER TABLE logs ADD COLUMN distance_from_border REAL")
	except sqlite3.OperationalError:
		pass
	try:
		cursor.execute("ALTER TABLE logs ADD COLUMN nearest_country TEXT")
	except sqlite3.OperationalError:
		pass
	try:
		cursor.execute("ALTER TABLE logs ADD COLUMN latitude REAL")
	except sqlite3.OperationalError:
		pass
	try:
		cursor.execute("ALTER TABLE logs ADD COLUMN longitude REAL")
	except sqlite3.OperationalError:
		pass
	connection.commit()
	connection.close()


def login_required(route_function):
	@wraps(route_function)
	def wrapped(*args, **kwargs):
		if "username" not in session:
			if expects_json_response():
				return jsonify({"error": "Authentication required. Please log in."}), 401
			return redirect(url_for("login"))
		return route_function(*args, **kwargs)

	return wrapped


def roles_required(*allowed_roles):
	def decorator(route_function):
		@wraps(route_function)
		def wrapped(*args, **kwargs):
			if "username" not in session:
				if expects_json_response():
					return jsonify({"error": "Authentication required. Please log in."}), 401
				return redirect(url_for("login"))

			current_role = session.get("role")
			if current_role not in allowed_roles:
				if expects_json_response():
					return jsonify({"error": "Access denied for your role."}), 403
				return render_template(
					"dashboard.html",
					user_name=session.get("username"),
					user_role=current_role,
					error="Access denied. Admin role required.",
				), 403

			return route_function(*args, **kwargs)

		return wrapped

	return decorator


def is_allowed_file(filename: str) -> bool:
	if "." not in filename:
		return False
	extension = filename.rsplit(".", 1)[1].lower()
	return extension in ALLOWED_EXTENSIONS


def get_upload_actor_key() -> str:
	username = session.get("username")
	if username:
		return f"user:{username}"
	return f"ip:{request.remote_addr or 'unknown'}"


def check_upload_rate_limit(actor_key: str) -> bool:
	now = time.time()
	cutoff = now - 60

	with UPLOAD_RATE_LOCK:
		history = UPLOAD_REQUEST_HISTORY[actor_key]
		while history and history[0] <= cutoff:
			history.popleft()

		if len(history) >= MAX_UPLOADS_PER_MINUTE:
			return False

		history.append(now)
		return True


def validate_image_file(image_file) -> str:
	filename = image_file.filename or ""
	if not is_allowed_file(filename):
		raise ValueError("Invalid file type. Allowed types: jpg, jpeg, png.")

	extension = filename.rsplit(".", 1)[1].lower()
	expected_format = {"jpg": "JPEG", "jpeg": "JPEG", "png": "PNG"}.get(extension)

	stream = image_file.stream
	try:
		stream.seek(0, os.SEEK_END)
		size = stream.tell()
		stream.seek(0)

		if size <= 0:
			raise ValueError("Uploaded file is empty.")
		if size > MAX_IMAGE_BYTES:
			max_mb = round(MAX_IMAGE_BYTES / (1024 * 1024), 2)
			raise ValueError(f"File too large. Maximum allowed size is {max_mb} MB.")

		with Image.open(stream) as image:
			image.verify()

		stream.seek(0)
		with Image.open(stream) as image:
			detected_format = (image.format or "").upper()
			width, height = image.size

		if not detected_format:
			raise ValueError("Unable to detect image encoding.")

		if expected_format and detected_format != expected_format:
			if detected_format in {"JPEG", "JPG", "PNG"}:
				raise ValueError("File extension does not match actual image content.")

		if width * height > MAX_IMAGE_PIXELS:
			raise ValueError("Image resolution is too large for secure processing.")

	except UnidentifiedImageError as error:
		raise ValueError("Uploaded file is not a valid image.") from error
	finally:
		stream.seek(0)

	return detected_format


def normalize_image_file(image_path: str, detected_format: str) -> None:
	if detected_format in {"JPEG", "JPG", "PNG"}:
		return

	with Image.open(image_path) as image:
		rgb_image = image.convert("RGB")
		extension = os.path.splitext(image_path)[1].lower()
		if extension == ".png":
			rgb_image.save(image_path, format="PNG")
		else:
			rgb_image.save(image_path, format="JPEG", quality=95)


def _rational_to_float(value) -> Optional[float]:
	try:
		if hasattr(value, "numerator") and hasattr(value, "denominator"):
			if value.denominator == 0:
				return None
			return float(value.numerator) / float(value.denominator)
		if isinstance(value, tuple) and len(value) == 2:
			numerator, denominator = value
			if float(denominator) == 0:
				return None
			return float(numerator) / float(denominator)
		return float(value)
	except (TypeError, ValueError, ZeroDivisionError):
		return None


def _gps_to_decimal(coordinates, reference) -> Optional[float]:
	if not coordinates or len(coordinates) < 3:
		return None

	degrees = _rational_to_float(coordinates[0])
	minutes = _rational_to_float(coordinates[1])
	seconds = _rational_to_float(coordinates[2])
	if degrees is None or minutes is None or seconds is None:
		return None

	decimal_value = degrees + (minutes / 60.0) + (seconds / 3600.0)
	reference_str = str(reference).upper() if reference is not None else ""
	if reference_str in {"S", "W"}:
		decimal_value *= -1
	return decimal_value


def extract_gps_coordinates(image_path: str) -> Tuple[Optional[float], Optional[float]]:
	try:
		with Image.open(image_path) as image:
			exif_data = image.getexif()
			if not exif_data:
				return None, None

			gps_info = exif_data.get_ifd(34853)
			if not gps_info:
				return None, None

			latitude = _gps_to_decimal(gps_info.get(2), gps_info.get(1))
			longitude = _gps_to_decimal(gps_info.get(4), gps_info.get(3))
			if latitude is None or longitude is None:
				return None, None

			return latitude, longitude
	except Exception:
		return None, None


def generate_sha256(file_path: str) -> str:
	hasher = hashlib.sha256()
	with open(file_path, "rb") as file:
		for chunk in iter(lambda: file.read(8192), b""):
			hasher.update(chunk)
	return hasher.hexdigest()


def insert_log(
	user: str,
	timestamp: str,
	image_hash: str,
	prediction_value: str,
	confidence_value: float,
	threat_level: str,
	distance_from_border: Optional[float],
	nearest_country: Optional[str],
	latitude: Optional[float],
	longitude: Optional[float],
) -> None:
	connection = get_db_connection()
	cursor = connection.cursor()
	cursor.execute(
		"""
		INSERT INTO logs (
			user,
			timestamp,
			image_hash,
			prediction,
			confidence,
			threat_level,
			distance_from_border,
			nearest_country,
			latitude,
			longitude
		)
		VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
		""",
		(
			user,
			timestamp,
			image_hash,
			prediction_value,
			confidence_value,
			threat_level,
			distance_from_border,
			nearest_country,
			latitude,
			longitude,
		),
	)
	connection.commit()
	connection.close()


def run_prediction(image_path: str) -> dict:
	predicted_class, confidence = predict_image(image_path)
	if float(confidence) < 0.6:
		return {
			"prediction": "unknown",
			"confidence": float(confidence),
			"threat": "REVIEW REQUIRED",
		}

	threat_map = {
		"armed_person": "HIGH",
		"army_person": "LOW",
		"drones": "HIGH",
		"normal_person": "MEDIUM",
		"ships_cluster": "HIGH",
	}
	threat_level = threat_map.get(predicted_class, "NONE")
	return {
		"prediction": predicted_class,
		"confidence": float(confidence),
		"threat": threat_level,
	}


def save_and_predict(image_file, user_name: str) -> dict:
	if image_file.filename == "":
		raise ValueError("No selected file.")

	detected_format = validate_image_file(image_file)

	safe_name = secure_filename(image_file.filename)
	extension = safe_name.rsplit(".", 1)[1].lower()
	unique_name = f"{uuid.uuid4().hex}.{extension}"
	image_path = os.path.join(app.config["UPLOAD_FOLDER"], unique_name)
	image_file.save(image_path)
	normalize_image_file(image_path, detected_format)
	# Image saved — extract GPS and run OCR
	latitude, longitude = extract_gps_coordinates(image_path)
	ocr_data = extract_text(image_path)
	text_detected = ocr_data.get("text_detected") if isinstance(ocr_data, dict) else ""

	# Landmark detection
	landmark_data = detect_landmark(image_path)
	landmark = landmark_data.get("landmark") if isinstance(landmark_data, dict) else "None"
	landmark_error = landmark_data.get("error") if isinstance(landmark_data, dict) else None

	# Scene/region detection
	scene_data = infer_scene(image_path)
	print(f"[DEBUG] Extracted GPS coordinates: latitude={latitude}, longitude={longitude}")
	geo_data = get_geo_info(latitude, longitude)

	image_hash = generate_sha256(image_path)
	prediction_result = run_prediction(image_path)

	prediction_value = prediction_result.get("prediction")
	confidence_value = prediction_result.get("confidence")
	threat_level = prediction_result.get("threat")

	if prediction_value is None or confidence_value is None or threat_level is None:
		raise RuntimeError("Prediction response is missing required fields.")

	timestamp = datetime.now(timezone.utc).isoformat()
	insert_log(
		user=user_name,
		timestamp=timestamp,
		image_hash=image_hash,
		prediction_value=str(prediction_value),
		confidence_value=float(confidence_value),
		threat_level=str(threat_level),
		distance_from_border=geo_data.get("distance_from_border"),
		nearest_country=geo_data.get("nearest_country"),
		latitude=geo_data.get("latitude"),
		longitude=geo_data.get("longitude"),
	)

	return {
		"file_name": unique_name,
		"prediction": str(prediction_value),
		"confidence": float(confidence_value),
		"threat": str(threat_level),
		"distance_from_border": geo_data.get("distance_from_border"),
		"nearest_country": geo_data.get("nearest_country"),
		"latitude": geo_data.get("latitude"),
		"longitude": geo_data.get("longitude"),
		"text_detected": text_detected,
		"landmark": landmark,
		"landmark_error": landmark_error,
		"scene_guess": scene_data.get("scene_guess"),
		"scene_confidence": scene_data.get("scene_confidence"),
	}


@app.route("/", methods=["GET"])
def home():
	return redirect(url_for("login"))


@app.route("/login", methods=["GET", "POST"])
def login():
	if request.method == "GET":
		if expects_json_response():
			return jsonify(
				{
					"message": "Send POST with username and password to log in.",
					"logged_in": "username" in session,
					"user": session.get("username"),
					"role": session.get("role"),
				}
			), 200
		return render_template("login.html")

	try:
		payload = request.get_json(silent=True) or {}
		username = payload.get("username") or request.form.get("username") or request.form.get("email")
		password = payload.get("password") or request.form.get("password")
		requested_role = payload.get("role") or request.form.get("role")
		api_mode = expects_json_response()

		if not username or not password:
			if api_mode:
				return jsonify({"error": "username and password are required."}), 400
			return render_template("login.html", error="Username and password are required."), 400

		connection = get_db_connection()
		cursor = connection.cursor()
		cursor.execute(
			"SELECT username, password_hash, role FROM users WHERE username = ?",
			(username,),
		)
		user_row = cursor.fetchone()
		connection.close()

		if not user_row:
			if api_mode:
				return jsonify({"error": "Invalid username or password."}), 401
			return render_template("login.html", error="Invalid username or password."), 401

		stored_hash = user_row[1]
		if not bcrypt.checkpw(password.encode("utf-8"), stored_hash.encode("utf-8")):
			if api_mode:
				return jsonify({"error": "Invalid username or password."}), 401
			return render_template("login.html", error="Invalid username or password."), 401

		if requested_role and requested_role != user_row[2]:
			if api_mode:
				return jsonify({"error": "Invalid role for this user."}), 403
			return render_template("login.html", error="Selected role does not match this user."), 403

		session["username"] = user_row[0]
		session["role"] = user_row[2]

		if not api_mode:
			return redirect(url_for("dashboard"))

		return jsonify(
			{
				"message": "login_success",
				"username": user_row[0],
				"role": user_row[2],
			}
		), 200

	except sqlite3.Error as error:
		if not expects_json_response():
			return render_template("login.html", error=f"Database error: {error}"), 500
		return jsonify({"error": f"Database error: {error}"}), 500


@app.route("/logout", methods=["GET", "POST"])
def logout():
	session.clear()
	if request.method == "GET":
		return redirect(url_for("login"))
	return jsonify({"message": "logout_success"}), 200


@app.route("/dashboard", methods=["GET"])
@login_required
def dashboard():
	return render_template(
		"dashboard.html",
		user_name=session.get("username"),
		user_role=session.get("role"),
	)


@app.route("/upload_page", methods=["GET", "POST"])
@login_required
def upload_page():
	if request.method == "GET":
		return render_template(
			"upload_page.html",
			user_role=session.get("role"),
			scene_guess=None,
			scene_confidence=None,
		)

	try:
		if "image" not in request.files:
			return render_template("upload_page.html", threat_level="NONE", user_role=session.get("role"))

		if not check_upload_rate_limit(get_upload_actor_key()):
			return render_template(
				"upload_page.html",
				threat_level="NONE",
				error=f"Too many upload attempts. Limit is {MAX_UPLOADS_PER_MINUTE} per minute.",
				user_role=session.get("role"),
			), 429

		result = save_and_predict(request.files["image"], session.get("username", "anonymous"))
		confidence_value = float(result["confidence"])
		if confidence_value <= 1:
			confidence_value *= 100

		return render_template(
			"upload_page.html",
			image_url=url_for("uploaded_file", filename=result["file_name"]),
			prediction=result["prediction"],
			confidence=round(confidence_value, 2),
			threat_level=result["threat"],
			user_role=session.get("role"),
			distance_from_border=result.get("distance_from_border"),
			nearest_country=result.get("nearest_country"),
			latitude=result.get("latitude"),
			longitude=result.get("longitude"),
			text_detected=result.get("text_detected"),
			landmark=result.get("landmark"),
			landmark_error=result.get("landmark_error"),
			scene_guess=result.get("scene_guess"),
			scene_confidence=result.get("scene_confidence"),
		)
	except Exception as error:
		return render_template(
			"upload_page.html",
			threat_level="NONE",
			error=str(error),
			user_role=session.get("role"),
			scene_guess=None,
			scene_confidence=None,
		), 400


@app.route("/logs", methods=["GET"])
@roles_required("admin")
def logs_page():
	connection = get_db_connection()
	cursor = connection.cursor()
	# Try to fetch new columns, fallback if not present
	try:
		cursor.execute(
			"SELECT user, prediction, confidence, threat_level, timestamp, distance_from_border, nearest_country, latitude, longitude FROM logs ORDER BY id DESC"
		)
		rows = cursor.fetchall()
		logs = [
			{
				"user": row[0],
				"prediction": row[1],
				"confidence": round(float(row[2]) * 100, 2) if float(row[2]) <= 1 else round(float(row[2]), 2),
				"threat_level": row[3],
				"timestamp": row[4],
				"distance_from_border": row[5],
				"nearest_country": row[6],
				"latitude": row[7],
				"longitude": row[8],
			}
			for row in rows
		]
	except sqlite3.OperationalError:
		cursor.execute(
			"SELECT user, prediction, confidence, threat_level, timestamp FROM logs ORDER BY id DESC"
		)
		rows = cursor.fetchall()
		logs = [
			{
				"user": row[0],
				"prediction": row[1],
				"confidence": round(float(row[2]) * 100, 2) if float(row[2]) <= 1 else round(float(row[2]), 2),
				"threat_level": row[3],
				"timestamp": row[4],
				"distance_from_border": None,
				"nearest_country": None,
				"latitude": None,
				"longitude": None,
			}
			for row in rows
		]
	connection.close()
	return render_template("logs.html", logs=logs)


@app.route("/uploads/<path:filename>", methods=["GET"])
@login_required
def uploaded_file(filename):
	return send_from_directory(app.config["UPLOAD_FOLDER"], filename)


@app.route("/upload", methods=["POST"])
@login_required
def upload_image():
	try:
		user_name = session.get("username", "anonymous")

		if not check_upload_rate_limit(get_upload_actor_key()):
			return jsonify({"error": f"Too many upload attempts. Limit is {MAX_UPLOADS_PER_MINUTE} per minute."}), 429

		# Supports both keys: single image via 'image' and multi-image via 'images'.
		files = []
		if "image" in request.files:
			files.append(request.files["image"])
		if "images" in request.files:
			files.extend(request.files.getlist("images"))

		files = [image_file for image_file in files if image_file and image_file.filename != ""]
		if not files:
			return jsonify({"error": "No image file provided. Use form-data key 'image' or 'images'."}), 400

		results = [save_and_predict(image_file, user_name) for image_file in files]

		if len(results) == 1:
			return jsonify({"message": "success", **results[0]}), 200

		return jsonify({"message": "success", "count": len(results), "results": results}), 200

	except ValueError as error:
		return jsonify({"error": str(error)}), 400
	except sqlite3.Error as error:
		return jsonify({"error": f"Database error: {error}"}), 500
	except RuntimeError as error:
		return jsonify({"error": str(error)}), 500
	except Exception as error:
		return jsonify({"error": f"Server error: {error}"}), 500


@app.route("/health", methods=["GET"])
def health_check():
	return jsonify({"status": "ok"}), 200


@app.errorhandler(413)
def request_entity_too_large(_error):
	max_mb = round(app.config["MAX_CONTENT_LENGTH"] / (1024 * 1024), 2)
	if expects_json_response():
		return jsonify({"error": f"Request too large. Maximum allowed size is {max_mb} MB."}), 413

	return render_template(
		"upload_page.html",
		threat_level="NONE",
		error=f"Request too large. Maximum allowed size is {max_mb} MB.",
		user_role=session.get("role"),
	), 413


if __name__ == "__main__":
	ensure_upload_folder()
	init_db()
	app.run(host="0.0.0.0", port=5000, debug=True)
