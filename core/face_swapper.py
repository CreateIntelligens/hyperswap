from functools import lru_cache
from typing import List, Optional

import cv2
import numpy

from core import face_detector, face_landmarker, face_recognizer, inference_manager, logger
from core.download import conditional_download_hashes, conditional_download_sources, resolve_download_url
from core.face_analyser import get_average_face, get_many_faces
from core.face_helper import paste_back, warp_face_by_face_landmark_5
from core.face_masker import create_box_mask, create_occlusion_mask
from core.face_selector import select_faces, sort_faces_by_order
from core.filesystem import resolve_relative_path
from core.thread_helper import conditional_thread_semaphore
from core.types import DownloadScope, Embedding, Face, InferencePool, ModelOptions, ModelSet, VisionFrame, FaceSwapOptions
from core.vision import unpack_resolution


INFERENCE_POOL : InferencePool = {}

def implode_pixel_boost(crop_vision_frame : VisionFrame, pixel_boost_total : int, model_size : tuple[int, int]) -> List[VisionFrame]:
	model_width, model_height = model_size
	pixel_boost_vision_frame = crop_vision_frame.reshape(model_height, pixel_boost_total, model_width, pixel_boost_total, 3)
	pixel_boost_vision_frame = pixel_boost_vision_frame.transpose(1, 3, 0, 2, 4).reshape(pixel_boost_total ** 2, model_height, model_width, 3)
	return list(pixel_boost_vision_frame)


def explode_pixel_boost(temp_vision_frames : List[VisionFrame], pixel_boost_total : int, model_size : tuple[int, int], pixel_boost_size : tuple[int, int]) -> VisionFrame:
	model_width, model_height = model_size
	pixel_boost_width, pixel_boost_height = pixel_boost_size
	crop_vision_frame = numpy.stack(temp_vision_frames).reshape(pixel_boost_total, pixel_boost_total, model_height, model_width, 3)
	crop_vision_frame = crop_vision_frame.transpose(2, 0, 3, 1, 4).reshape(pixel_boost_height, pixel_boost_width, 3)
	return crop_vision_frame


# @lru_cache()
def create_static_model_set(download_scope : DownloadScope) -> ModelSet:
	return {
		'hyperswap_256':
		{
			'hashes':
			{
				'face_swapper':
				{
					'url': resolve_download_url('models-3.3.0', 'hyperswap_1a_256.hash'),
					'path': resolve_relative_path('../.assets/models/hyperswap_1a_256.hash')
				}
			},
			'sources':
			{
				'face_swapper':
				{
					'url': resolve_download_url('models-3.3.0', 'hyperswap_1a_256.onnx'),
					'path': resolve_relative_path('../.assets/models/hyperswap_1a_256.onnx')
				}
			},
			'type': 'hyperswap',
			'template': 'arcface_128',
			'size': (256, 256),
			'mean': [ 0.5, 0.5, 0.5 ],
			'standard_deviation': [ 0.5, 0.5, 0.5 ]
		}
	}


def get_inference_pool(model_name: str) -> InferencePool:
	global INFERENCE_POOL

	model_sources = get_model_options().get('sources')
	model_context = __name__ + '.' + model_name
	source_model_names = list(model_sources.keys())

	if not INFERENCE_POOL.get(model_context):
		INFERENCE_POOL[model_context] = inference_manager.get_inference_pool(__name__, source_model_names, model_sources)
	return INFERENCE_POOL.get(model_context)


def clear_inference_pool(model_name: str) -> None:
	global INFERENCE_POOL

	model_context = __name__ + '.' + model_name
	if INFERENCE_POOL.get(model_context):
		inference_manager.clear_inference_pool(__name__, [ model_name ])
		INFERENCE_POOL[model_context] = None


def get_model_options() -> ModelOptions:
	return create_static_model_set('full').get('hyperswap_256')


def pre_check() -> bool:
	model_hash_set = get_model_options().get('hashes')
	model_source_set = get_model_options().get('sources')
	return conditional_download_hashes(model_hash_set) and conditional_download_sources(model_source_set)

def swap_face(source_face : Face, target_face : Face, temp_vision_frame : VisionFrame, options: FaceSwapOptions) -> VisionFrame:
	"""
	執行單一臉部的換臉操作。
	"""
	model_template = get_model_options().get('template')
	model_size = get_model_options().get('size')
	pixel_boost_size = unpack_resolution(options.face_swapper_pixel_boost)
	pixel_boost_total_w = max(1, pixel_boost_size[0] // model_size[0])
	pixel_boost_total_h = max(1, pixel_boost_size[1] // model_size[1])
	pixel_boost_total = pixel_boost_total_w if pixel_boost_total_w == pixel_boost_total_h else 1

	crop_vision_frame, affine_matrix = warp_face_by_face_landmark_5(
		temp_vision_frame,
		target_face.landmark_set.get('5/68'),
		model_template,
		pixel_boost_size
	)
	crop_masks = []

	if 'box' in options.face_mask_types:
		box_mask = create_box_mask(
			crop_vision_frame,
			options.face_mask_blur,
			options.face_mask_padding
		)
		crop_masks.append(box_mask)

	if 'occlusion' in options.face_mask_types:
		occlusion_mask = create_occlusion_mask(crop_vision_frame, options)
		crop_masks.append(occlusion_mask)

	if pixel_boost_total > 1:
		temp_vision_frames = []
		for pixel_boost_vision_frame in implode_pixel_boost(crop_vision_frame, pixel_boost_total, model_size):
			pixel_boost_vision_frame = prepare_crop_frame(pixel_boost_vision_frame)
			pixel_boost_vision_frame = forward_swap_face(source_face, target_face, pixel_boost_vision_frame, options)
			pixel_boost_vision_frame = normalize_crop_frame(pixel_boost_vision_frame)
			temp_vision_frames.append(pixel_boost_vision_frame)
		crop_vision_frame = explode_pixel_boost(temp_vision_frames, pixel_boost_total, model_size, pixel_boost_size)
	else:
		crop_vision_frame = prepare_crop_frame(crop_vision_frame)
		crop_vision_frame = forward_swap_face(source_face, target_face, crop_vision_frame, options)
		crop_vision_frame = normalize_crop_frame(crop_vision_frame)

	crop_mask = numpy.minimum.reduce(crop_masks).clip(0, 1) if crop_masks else numpy.ones(crop_vision_frame.shape[:2])
	paste_vision_frame = paste_back(temp_vision_frame, crop_vision_frame, crop_mask, affine_matrix)
	return paste_vision_frame

def forward_swap_face(source_face : Face, target_face : Face, crop_vision_frame : VisionFrame, options: FaceSwapOptions) -> VisionFrame:
	"""
	執行 ONNX 推理進行換臉。
	"""
	face_swapper = get_inference_pool(options.face_swapper_model).get('face_swapper')
	face_swapper_inputs = {}

	for face_swapper_input in face_swapper.get_inputs():
		if face_swapper_input.name == 'source':
			source_embedding = prepare_source_embedding(source_face)
			source_embedding = balance_source_embedding(source_embedding, target_face.embedding, options)
			face_swapper_inputs[face_swapper_input.name] = source_embedding
		if face_swapper_input.name == 'target':
			face_swapper_inputs[face_swapper_input.name] = crop_vision_frame

	with conditional_thread_semaphore():
		crop_vision_frame = face_swapper.run(None, face_swapper_inputs)[0][0]

	return crop_vision_frame

def prepare_source_embedding(source_face : Face) -> Embedding:
	"""
	準備 hyperswap 所需的 source embedding。
	"""
	source_embedding = source_face.embedding_norm.reshape((1, -1))
	return source_embedding

def balance_source_embedding(source_embedding : Embedding, target_embedding : Embedding, options: FaceSwapOptions) -> Embedding:
	"""
	根據 weight 參數平衡 source 和 target embedding。
	"""
	face_swapper_weight = options.face_swapper_weight
	face_swapper_weight = numpy.interp(face_swapper_weight, [ 0, 1 ], [ 0.35, -0.35 ]).astype(numpy.float32)

	target_embedding = target_embedding / numpy.linalg.norm(target_embedding)
	source_embedding = source_embedding.reshape(1, -1)
	target_embedding = target_embedding.reshape(1, -1)
	source_embedding = source_embedding * (1 - face_swapper_weight) + target_embedding * face_swapper_weight
	return source_embedding

def prepare_crop_frame(crop_vision_frame : VisionFrame) -> VisionFrame:
	"""
	前處理裁切的臉部影像。
	"""
	model_mean = get_model_options().get('mean')
	model_standard_deviation = get_model_options().get('standard_deviation')

	crop_vision_frame = crop_vision_frame[:, :, ::-1] / 255.0
	crop_vision_frame = (crop_vision_frame - model_mean) / model_standard_deviation
	crop_vision_frame = crop_vision_frame.transpose(2, 0, 1)
	crop_vision_frame = numpy.expand_dims(crop_vision_frame, axis = 0).astype(numpy.float32)
	return crop_vision_frame

def normalize_crop_frame(crop_vision_frame : VisionFrame) -> VisionFrame:
	"""
	後處理換臉後的影像。
	"""
	model_mean = get_model_options().get('mean')
	model_standard_deviation = get_model_options().get('standard_deviation')

	crop_vision_frame = crop_vision_frame.transpose(1, 2, 0)
	crop_vision_frame = crop_vision_frame * model_standard_deviation + model_mean
	crop_vision_frame = crop_vision_frame.clip(0, 1)
	crop_vision_frame = crop_vision_frame[:, :, ::-1] * 255
	return crop_vision_frame

def extract_source_face(source_vision_frames : List[VisionFrame], options: FaceSwapOptions) -> Optional[Face]:

	"""

	從多張 source 影像中提取平均臉部特徵。

	"""

	source_faces = []



	if source_vision_frames:

		for source_vision_frame in source_vision_frames:

			temp_faces = get_many_faces([source_vision_frame], options)

			temp_faces = sort_faces_by_order(temp_faces, 'large-small')

			if temp_faces:

				source_faces.append(temp_faces[0])



	return get_average_face(source_faces)





def process_frame(

	source_vision_frames : List[VisionFrame],

	reference_vision_frame : VisionFrame,

	target_vision_frame : VisionFrame,

	options: FaceSwapOptions

) -> VisionFrame:

	"""

	處理單一影格的換臉。



	Args:

		source_vision_frames: Source 臉部影像列表

		reference_vision_frame: 用於臉部選擇的參考影像

		target_vision_frame: 要進行換臉的目標影像

		options: 換臉配置



	Returns:

		換臉後的影像

	"""

	temp_vision_frame = target_vision_frame.copy()

	source_face = extract_source_face(source_vision_frames, options)

	# NOTE: select_faces is updated below to accept options

	target_faces = select_faces(reference_vision_frame, target_vision_frame, options)



	if source_face and target_faces:

		for target_face in target_faces:

			temp_vision_frame = swap_face(source_face, target_face, temp_vision_frame, options)



	return temp_vision_frame
