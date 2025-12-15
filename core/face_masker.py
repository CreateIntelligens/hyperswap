from functools import lru_cache
from typing import List, Tuple

import cv2
import numpy

import core.choices as choices
from core import inference_manager, state_manager
from core.download import conditional_download_hashes, conditional_download_sources, resolve_download_url
from core.filesystem import resolve_relative_path
from core.thread_helper import conditional_thread_semaphore
from core.types import DownloadScope, DownloadSet, FaceLandmark68, FaceMaskArea, FaceMaskRegion, InferencePool, Mask, ModelSet, Padding, VisionFrame, FaceSwapOptions


# @lru_cache()
def create_static_model_set(download_scope : DownloadScope) -> ModelSet:
	return {		
		'bisenet_resnet_18':
		{
			'__metadata__':
			{
				'vendor': 'yakhyo',
				'license': 'MIT',
				'year': 2024
			},
			'hashes':
			{
				'face_parser':
				{
					'url': resolve_download_url('models-3.1.0', 'bisenet_resnet_18.hash'),
					'path': resolve_relative_path('../.assets/models/bisenet_resnet_18.hash')
				}
			},
			'sources':
			{
				'face_parser':
				{
					'url': resolve_download_url('models-3.1.0', 'bisenet_resnet_18.onnx'),
					'path': resolve_relative_path('../.assets/models/bisenet_resnet_18.onnx')
				}
			},
			'size': (512, 512)
		},
		'bisenet_resnet_34':
		{
			'__metadata__':
			{
				'vendor': 'yakhyo',
				'license': 'MIT',
				'year': 2024
			},
			'hashes':
			{
				'face_parser':
				{
					'url': resolve_download_url('models-3.0.0', 'bisenet_resnet_34.hash'),
					'path': resolve_relative_path('../.assets/models/bisenet_resnet_34.hash')
				}
			},
			'sources':
			{
				'face_parser':
				{
					'url': resolve_download_url('models-3.0.0', 'bisenet_resnet_34.onnx'),
					'path': resolve_relative_path('../.assets/models/bisenet_resnet_34.onnx')
				}
			},
			'size': (512, 512)
		},
		'xseg_1':
		{
			'hashes':
			{
				'face_occluder':
				{
					'url': resolve_download_url('models-3.0.0', 'xseg_1.hash'),
					'path': resolve_relative_path('../.assets/models/xseg_1.hash')
				}
			},
			'sources':
			{
				'face_occluder':
				{
					'url': resolve_download_url('models-3.0.0', 'xseg_1.onnx'),
					'path': resolve_relative_path('../.assets/models/xseg_1.onnx')
				}
			},
			'size': (256, 256)
		},
		'xseg_2':
		{
			'hashes':
			{
				'face_occluder':
				{
					'url': resolve_download_url('models-3.0.0', 'xseg_2.hash'),
					'path': resolve_relative_path('../.assets/models/xseg_2.hash')
				}
			},
			'sources':
			{
				'face_occluder':
				{
					'url': resolve_download_url('models-3.0.0', 'xseg_2.onnx'),
					'path': resolve_relative_path('../.assets/models/xseg_2.onnx')
				}
			},
			'size': (256, 256)
		},
		'xseg_3':
		{
			'hashes':
			{
				'face_occluder':
				{
					'url': resolve_download_url('models-3.0.0', 'xseg_3.hash'),
					'path': resolve_relative_path('../.assets/models/xseg_3.hash')
				}
			},
			'sources':
			{
				'face_occluder':
				{
					'url': resolve_download_url('models-3.0.0', 'xseg_3.onnx'),
					'path': resolve_relative_path('../.assets/models/xseg_3.onnx')
				}
			},
			'size': (256, 256)
		}
	}


def get_inference_pool(model_names: List[str]) -> InferencePool:
	# This function now expects explicit model names
	_, model_source_set = collect_model_downloads() # Still rely on global config for sources if needed, or we can look them up dynamically
	# Actually, collect_model_downloads filters by state_manager. We should just get the full set or specific ones.
	# For simplicity, let's just get the sources for the requested models directly from create_static_model_set
	
	full_model_set = create_static_model_set('full')
	relevant_source_set = {}
	for name in model_names:
		if name in full_model_set:
			# Merge sources
			sources = full_model_set[name].get('sources')
			if sources:
				relevant_source_set.update(sources)
	
	# Pass the correct model_names to inference_manager. 
	# Note: inference_manager.get_inference_pool expects a context key.
	# If we pass multiple models, we might need a combined key or call it multiple times.
	# Looking at original code: inference_manager.get_inference_pool(__name__, model_names, model_source_set)
	# It seems inference_manager handles multiple models under one context (__name__).
	# This is fine as long as __name__ is unique per module.
	return inference_manager.get_inference_pool(__name__, model_names, relevant_source_set)


def clear_inference_pool(model_names: List[str]) -> None:
	inference_manager.clear_inference_pool(__name__, model_names)


def collect_model_downloads() -> Tuple[DownloadSet, DownloadSet]:
	# Keep using state_manager for default download behavior (at startup)
	model_set = create_static_model_set('full')
	model_hash_set = {}
	model_source_set = {}

	# Check what is configured in state_manager for downloading
	parser = state_manager.get_item('face_parser_model')
	if parser in model_set:
		model_hash_set[parser] = model_set.get(parser).get('hashes').get('face_parser')
		model_source_set[parser] = model_set.get(parser).get('sources').get('face_parser')
	
	occluder = state_manager.get_item('face_occluder_model')
	if occluder == 'many':
		for name in ['xseg_1', 'xseg_2', 'xseg_3']:
			model_hash_set[name] = model_set.get(name).get('hashes').get('face_occluder')
			model_source_set[name] = model_set.get(name).get('sources').get('face_occluder')
	elif occluder in model_set:
		model_hash_set[occluder] = model_set.get(occluder).get('hashes').get('face_occluder')
		model_source_set[occluder] = model_set.get(occluder).get('sources').get('face_occluder')

	return model_hash_set, model_source_set


def pre_check() -> bool:
	model_hash_set, model_source_set = collect_model_downloads()
	return conditional_download_hashes(model_hash_set) and conditional_download_sources(model_source_set)


def create_box_mask(crop_vision_frame : VisionFrame, face_mask_blur : float, face_mask_padding : Padding) -> Mask:
	crop_size = crop_vision_frame.shape[:2][::-1]
	blur_amount = int(crop_size[0] * 0.5 * face_mask_blur)
	blur_area = max(blur_amount // 2, 1)
	box_mask : Mask = numpy.ones(crop_size).astype(numpy.float32)
	box_mask[:max(blur_area, int(crop_size[1] * face_mask_padding[0] / 100)), :] = 0
	box_mask[-max(blur_area, int(crop_size[1] * face_mask_padding[2] / 100)):, :] = 0
	box_mask[:, :max(blur_area, int(crop_size[0] * face_mask_padding[3] / 100))] = 0
	box_mask[:, -max(blur_area, int(crop_size[0] * face_mask_padding[1] / 100)):] = 0

	if blur_amount > 0:
		box_mask = cv2.GaussianBlur(box_mask, (0, 0), blur_amount * 0.25)
	return box_mask


def create_occlusion_mask(crop_vision_frame : VisionFrame, options: FaceSwapOptions) -> Mask:
	temp_masks = []

	if options.face_occluder_model == 'many':
		model_names = [ 'xseg_1', 'xseg_2', 'xseg_3' ]
	else:
		model_names = [ options.face_occluder_model ]

	for model_name in model_names:
		model_size = create_static_model_set('full').get(model_name).get('size')
		prepare_vision_frame = cv2.resize(crop_vision_frame, model_size)
		prepare_vision_frame = numpy.expand_dims(prepare_vision_frame, axis = 0).astype(numpy.float32) / 255.0
		prepare_vision_frame = prepare_vision_frame.transpose(0, 1, 2, 3)
		temp_mask = forward_occlude_face(prepare_vision_frame, model_name) # Pass model_name
		temp_mask = temp_mask.transpose(0, 1, 2).clip(0, 1).astype(numpy.float32)
		temp_mask = cv2.resize(temp_mask, crop_vision_frame.shape[:2][::-1])
		temp_masks.append(temp_mask)

	occlusion_mask = numpy.minimum.reduce(temp_masks)
	occlusion_mask = (cv2.GaussianBlur(occlusion_mask.clip(0, 1), (0, 0), 5).clip(0.5, 1) - 0.5) * 2
	return occlusion_mask

def create_area_mask(crop_vision_frame : VisionFrame, face_landmark_68 : FaceLandmark68, face_mask_areas : List[FaceMaskArea]) -> Mask:
	# This function doesn't depend on state_manager, but face_mask_areas is passed in.
	# We can keep it as is, caller (face_swapper) should pass the list from options.
	crop_size = crop_vision_frame.shape[:2][::-1]
	landmark_points = []

	for face_mask_area in face_mask_areas:
		if face_mask_area in choices.face_mask_area_set:
			landmark_points.extend(choices.face_mask_area_set.get(face_mask_area))

	convex_hull = cv2.convexHull(face_landmark_68[landmark_points].astype(numpy.int32))
	area_mask = numpy.zeros(crop_size).astype(numpy.float32)
	cv2.fillConvexPoly(area_mask, convex_hull, 1.0) # type: ignore[call-overload]
	area_mask = (cv2.GaussianBlur(area_mask.clip(0, 1), (0, 0), 5).clip(0.5, 1) - 0.5) * 2
	return area_mask

def create_region_mask(crop_vision_frame : VisionFrame, face_mask_regions : List[FaceMaskRegion], options: FaceSwapOptions) -> Mask:
	model_name = options.face_parser_model
	model_size = create_static_model_set('full').get(model_name).get('size')
	prepare_vision_frame = cv2.resize(crop_vision_frame, model_size)
	prepare_vision_frame = prepare_vision_frame[:, :, ::-1].astype(numpy.float32) / 255.0
	prepare_vision_frame = numpy.subtract(prepare_vision_frame, numpy.array([ 0.485, 0.456, 0.406 ]).astype(numpy.float32))
	prepare_vision_frame = numpy.divide(prepare_vision_frame, numpy.array([ 0.229, 0.224, 0.225 ]).astype(numpy.float32))
	prepare_vision_frame = numpy.expand_dims(prepare_vision_frame, axis = 0)
	prepare_vision_frame = prepare_vision_frame.transpose(0, 3, 1, 2)
	region_mask = forward_parse_face(prepare_vision_frame, model_name)
	region_mask = numpy.isin(region_mask.argmax(0), [ choices.face_mask_region_set.get(face_mask_region) for face_mask_region in face_mask_regions ])
	region_mask = cv2.resize(region_mask.astype(numpy.float32), crop_vision_frame.shape[:2][::-1])
	region_mask = (cv2.GaussianBlur(region_mask.clip(0, 1), (0, 0), 5).clip(0.5, 1) - 0.5) * 2
	return region_mask

def forward_occlude_face(prepare_vision_frame : VisionFrame, model_name : str) -> Mask:
	face_occluder = get_inference_pool([model_name]).get(model_name) # Pass list

	with conditional_thread_semaphore():
		occlusion_mask : Mask = face_occluder.run(None,
		{
			'input': prepare_vision_frame
		})[0][0]

	return occlusion_mask

def forward_parse_face(prepare_vision_frame : VisionFrame, model_name: str) -> Mask:
	face_parser = get_inference_pool([model_name]).get(model_name)

	with conditional_thread_semaphore():
		region_mask : Mask = face_parser.run(None,
		{
			'input': prepare_vision_frame
		})[0][0]

	return region_mask