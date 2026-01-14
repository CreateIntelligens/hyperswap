import base64
import io
import os
import sys
from pathlib import Path
from typing import Optional

os.environ.setdefault('ORT_LOGGING_LEVEL', '3')

import cv2
import numpy
from fastapi import FastAPI, HTTPException, File, UploadFile, Form
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from core import face_classifier, face_detector, face_landmarker, face_recognizer, logger, state_manager
from core.execution import get_available_execution_providers
from core import face_swapper
from core.types import VisionFrame, FaceSwapOptions


class SwapRequest(BaseModel):
	source_image: str = Field(..., description='Base64-encoded source face image (JPEG/PNG).')
	target_image: str = Field(..., description='Base64-encoded target image (JPEG/PNG).')
	reference_image: Optional[str] = Field(None, description='Optional reference image for face selection. Defaults to target.')
	face_swapper_weight: float = Field(0.5, ge=0.0, le=1.0, description='Swap weight (0=more source, 1=more target).')
	face_selector_mode: Optional[str] = Field(None, description='Face selector mode: many | one | reference.')
	face_selector_order: Optional[str] = Field(None, description='Ordering when mode=one or many.')
	reference_face_position: Optional[int] = Field(None, ge=0, description='Index in reference gallery when mode=reference.')
	reference_face_distance: Optional[float] = Field(None, ge=0.0, le=1.0, description='Distance threshold for reference matching.')


class SwapResponse(BaseModel):
	image_base64: str


app = FastAPI(title='HyperSwap Service', version='0.1.0')
_state_initialized = False
STATIC_DIR = Path(__file__).resolve().parent / 'static'

if STATIC_DIR.exists():
	app.mount('/static', StaticFiles(directory=STATIC_DIR), name='static')


def _init_defaults() -> None:
	"""
	初始化 state manager 的預設值。
	"""
	global _state_initialized
	if _state_initialized:
		return

	execution_providers = ['cpu']
	if os.getenv('ENABLE_GPU', '').lower() in ['1', 'true', 'yes']:
		available_execution_providers = get_available_execution_providers()
		if 'cuda' in available_execution_providers:
			execution_providers = ['cuda', 'cpu']

	print(f"\n[CHECK] Configured Execution Providers: {execution_providers}")
	if 'cuda' in execution_providers:
		print("[CHECK] GPU (CUDA) is ENABLED and selected.\n")
	else:
		print("[CHECK] GPU is NOT enabled. Using CPU.\n")

	state_manager.init_item('execution_device_ids', [0])
	state_manager.init_item('execution_providers', execution_providers)
	state_manager.init_item('execution_thread_count', 4)
	state_manager.init_item('download_scope', 'full')
	state_manager.init_item('download_providers', ['github', 'huggingface'])
	state_manager.init_item('log_level', 'info')

	# Detector / landmarker defaults
	state_manager.init_item('face_detector_model', 'yolo_face')
	state_manager.init_item('face_detector_size', '640x640')
	state_manager.init_item('face_detector_margin', [0, 0, 0, 0])
	state_manager.init_item('face_detector_angles', [0])
	state_manager.init_item('face_detector_score', 0.5)
	state_manager.init_item('face_landmarker_model', '2dfan4')
	state_manager.init_item('face_landmarker_score', 0.5)

	# Face selector defaults
	state_manager.init_item('face_selector_mode', 'reference')
	state_manager.init_item('face_selector_order', 'large-small')
	state_manager.init_item('reference_face_position', 0)
	state_manager.init_item('reference_face_distance', 0.6)

	# Face mask defaults
	state_manager.init_item('face_mask_types', ['box'])
	state_manager.init_item('face_mask_blur', 0.3)
	state_manager.init_item('face_mask_padding', [0, 0, 0, 0])

	# Face swapper defaults
	state_manager.init_item('face_swapper_model', 'hyperswap_256')
	state_manager.init_item('face_swapper_pixel_boost', '256x256')
	state_manager.init_item('face_swapper_weight', 0.5)

	_state_initialized = True


def _decode_image(data_uri: str) -> VisionFrame:
	if ',' in data_uri and data_uri.strip().startswith('data:'):
		_, base64_data = data_uri.split(',', 1)
	else:
		base64_data = data_uri

	try:
		raw_bytes = base64.b64decode(base64_data)
	except Exception as exc:
		raise HTTPException(status_code=400, detail='Invalid base64 image') from exc

	image_array = numpy.frombuffer(raw_bytes, dtype=numpy.uint8)
	vision_frame = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

	if vision_frame is None:
		raise HTTPException(status_code=400, detail='Unable to decode image')
	return vision_frame


def _encode_image(vision_frame: VisionFrame) -> str:
	success, buffer = cv2.imencode('.jpg', vision_frame)
	if not success:
		raise HTTPException(status_code=500, detail='Failed to encode output image')
	return 'data:image/jpeg;base64,' + base64.b64encode(buffer).decode('ascii')


def _ensure_face_swapper_ready() -> None:
	face_swapper.pre_check()
	model_name = state_manager.get_item('face_swapper_model')
	inference_pool = face_swapper.get_inference_pool(model_name)

	if not inference_pool.get('face_swapper'):
		face_swapper.clear_inference_pool(model_name)
		inference_pool = face_swapper.get_inference_pool(model_name)

	if not inference_pool.get('face_swapper'):
		logger.error('Face swapper model not loaded; check model downloads.', __name__)
		raise HTTPException(status_code=503, detail='Face swapper model not loaded yet. Please retry after models finish downloading.')


def _ensure_models() -> None:
	face_detector.pre_check()
	face_landmarker.pre_check()
	face_recognizer.pre_check()
	face_classifier.pre_check()
	face_swapper.pre_check()

def swap(payload: SwapRequest) -> SwapResponse:
	_init_defaults()
	_ensure_face_swapper_ready()

	options = FaceSwapOptions(
		face_swapper_weight=payload.face_swapper_weight
	)
	if payload.face_selector_mode:
		options.face_selector_mode = payload.face_selector_mode
	if payload.face_selector_order:
		options.face_selector_order = payload.face_selector_order
	if payload.reference_face_position is not None:
		options.reference_face_position = payload.reference_face_position
	if payload.reference_face_distance is not None:
		options.reference_face_distance = payload.reference_face_distance

	source_frame = _decode_image(payload.source_image)
	target_frame = _decode_image(payload.target_image)
	reference_frame = _decode_image(payload.reference_image) if payload.reference_image else target_frame

	result_frame = face_swapper.process_frame(
		source_vision_frames=[source_frame],
		reference_vision_frame=reference_frame,
		target_vision_frame=target_frame,
		options=options
	)

	return SwapResponse(image_base64=_encode_image(result_frame))


@app.on_event('startup')
async def _startup() -> None:
	_init_defaults()
	try:
		_ensure_models()
	except Exception as exc:
		logger.warn(f'Model preload failed: {exc}', __name__)


@app.get('/health')
async def health() -> dict[str, str]:
	return {'status': 'ok'}


@app.get('/', response_class=HTMLResponse)
async def demo_page() -> HTMLResponse:
	demo_file = STATIC_DIR / 'demo.html'
	if not demo_file.exists():
		raise HTTPException(status_code=404, detail='Demo page not found')
	return HTMLResponse(demo_file.read_text(encoding='utf-8'))


def _perform_swap_and_return_image(payload: SwapRequest) -> StreamingResponse:
	"""
	執行換臉並直接回傳圖片檔案。
	"""
	try:
		result = swap(payload)
		result_frame = _decode_image(result.image_base64)

		_, buffer = cv2.imencode('.jpg', result_frame)
		return StreamingResponse(io.BytesIO(buffer.tobytes()), media_type='image/jpeg')
	finally:
		model_name = state_manager.get_item('face_swapper_model')
		face_swapper.clear_inference_pool(model_name)


@app.post('/swap')
async def swap_endpoint(
	source_image: Optional[UploadFile] = File(None),
	target_image: Optional[UploadFile] = File(None),
	reference_image: Optional[UploadFile] = File(None),
	face_swapper_weight: float = Form(0.5),
	face_selector_mode: Optional[str] = Form(None),
	face_selector_order: Optional[str] = Form(None),
	reference_face_position: Optional[int] = Form(None),
	reference_face_distance: Optional[float] = Form(None),
	request=None
):
	"""
	支援檔案上傳的換臉 API，直接回傳圖片檔案。
	"""
	if source_image is None or target_image is None:
		raise HTTPException(status_code=400, detail='Missing source_image or target_image')

	source_data = await source_image.read()
	target_data = await target_image.read()
	reference_data = await reference_image.read() if reference_image else None

	source_b64 = f"data:image/jpeg;base64,{base64.b64encode(source_data).decode()}"
	target_b64 = f"data:image/jpeg;base64,{base64.b64encode(target_data).decode()}"
	reference_b64 = f"data:image/jpeg;base64,{base64.b64encode(reference_data).decode()}" if reference_data else None

	payload = SwapRequest(
		source_image=source_b64,
		target_image=target_b64,
		reference_image=reference_b64,
		face_swapper_weight=face_swapper_weight,
		face_selector_mode=face_selector_mode,
		face_selector_order=face_selector_order,
		reference_face_position=reference_face_position,
		reference_face_distance=reference_face_distance
	)

	return _perform_swap_and_return_image(payload)


@app.post('/swap-json', response_model=SwapResponse)
async def swap_json_endpoint(payload: SwapRequest) -> SwapResponse:
	"""
	使用 JSON 和 Base64 編碼圖片進行換臉，回傳 JSON 格式的 Base64 圖片。
	"""
	_init_defaults()
	_ensure_face_swapper_ready()

	try:
		result = swap(payload)
		return result
	finally:
		model_name = state_manager.get_item('face_swapper_model')
		face_swapper.clear_inference_pool(model_name)