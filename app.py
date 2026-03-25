import argparse
import logging
import torch
import tqdm
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor, AutoModelForImageTextToText

from clams import ClamsApp, Restifier
from clams.appmetadata import AppMetadata
from mmif import Mmif, View, AnnotationTypes, DocumentTypes
from mmif.utils import video_document_helper as vdh

from metadata import OCR_PROMPT, DEDUP_PROMPT


class CreditsOcr(ClamsApp):

    def __init__(self, model_name="Qwen/Qwen3-VL-8B-Instruct"):
        super().__init__()
        if torch.cuda.is_available():
            self.device = "cuda"
            self.logger.info(f"Using GPU: {torch.cuda.get_device_name()}")
        else:
            self.device = "cpu"
            self.logger.info("Using CPU")

        self.logger.info(f"Loading model from {model_name}")
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_name, dtype=torch.bfloat16
        )
        if self.device == "cuda":
            self.model = self.model.to(self.device)
        self.model.eval()
        self.logger.info("Model loaded successfully")

    def _appmetadata(self) -> AppMetadata:
        pass

    def vlm_image(self, image, prompt, max_new_tokens=512):
        """Run VLM on a single image with the given prompt."""
        messages = [{"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": prompt}
        ]}]
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(
            text=[text], images=image_inputs, videos=video_inputs,
            padding=True, return_tensors="pt"
        ).to(self.device)
        if 'pixel_values' in inputs and inputs['pixel_values'] is not None:
            inputs['pixel_values'] = inputs['pixel_values'].to(dtype=torch.bfloat16)
        output_ids = self.model.generate(**inputs, max_new_tokens=max_new_tokens)
        trimmed = output_ids[:, inputs.input_ids.shape[1]:]
        return self.processor.batch_decode(
            trimmed, skip_special_tokens=True
        )[0].strip()

    def vlm_text(self, prompt, max_new_tokens=1024):
        """Run text-only inference (for deduplication)."""
        messages = [{"role": "user", "content": prompt}]
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.processor(
            text=[text], padding=True, return_tensors="pt"
        ).to(self.device)
        output_ids = self.model.generate(**inputs, max_new_tokens=max_new_tokens)
        trimmed = output_ids[:, inputs.input_ids.shape[1]:]
        return self.processor.batch_decode(
            trimmed, skip_special_tokens=True
        )[0].strip()

    def _annotate(self, mmif: Mmif, **parameters) -> Mmif:
        self.logger.debug(f"Parameters: {parameters}")

        label = parameters.get('label', 'Credits')
        app_uri = parameters.get('appUri', '')
        ocr_prompt = parameters.get('ocrPrompt', OCR_PROMPT)
        dedup_prompt = parameters.get('deduplicationPrompt', DEDUP_PROMPT)
        max_new_tokens = int(parameters.get('maxNewTokens', 512))

        # Find matching TimeFrames
        all_views = mmif.get_all_views_contain(AnnotationTypes.TimeFrame)
        timeframes = []
        for view in all_views:
            if app_uri and app_uri not in view.metadata.app:
                continue
            timeframes.extend(view.get_annotations(AnnotationTypes.TimeFrame))

        if label:
            label_lower = label.lower()
            timeframes = [tf for tf in timeframes
                          if (tf.get_property('label') or '').lower()
                          == label_lower]

        if not timeframes:
            self.logger.warning(f"No timeframes found with label='{label}'")
            return mmif

        if parameters.get('testing', False):
            timeframes = timeframes[:1]
            self.logger.info("Testing mode: processing 1 timeframe")

        video_doc = mmif.get_documents_by_type(DocumentTypes.VideoDocument)[0]
        try:
            video_fps = float(video_doc.get_property('fps'))
        except Exception:
            video_fps = 29.97

        # Cache views for resolving TimePoint targets
        view_cache = {}

        def get_timepoint_ms(tp_id):
            """Resolve a TimePoint ID to its value in milliseconds."""
            vid = tp_id.split(':')[0]
            if vid not in view_cache:
                try:
                    view_cache[vid] = mmif.get_view_by_id(vid)
                except Exception:
                    return None
            view = view_cache[vid]
            if not view:
                return None
            try:
                ann = view.annotations.get(tp_id)
                if ann and ann.at_type == AnnotationTypes.TimePoint:
                    return vdh.convert_timepoint(mmif, ann, 'milliseconds')
            except Exception:
                pass
            return None

        new_view: View = mmif.new_view()
        self.sign_view(new_view, parameters)
        new_view.new_contain(
            AnnotationTypes.TimePoint,
            document=video_doc.id,
            timeUnit='frames')
        new_view.new_contain(DocumentTypes.TextDocument)
        new_view.new_contain(AnnotationTypes.Alignment)

        for timeframe in tqdm.tqdm(timeframes, desc="Processing credits"):
            # Resolve TimeFrame time range to frame numbers
            start = timeframe.get_property('start')
            end = timeframe.get_property('end')

            if start is not None and end is not None:
                # Direct start/end properties
                time_unit = (timeframe.get_property('timeUnit')
                             or 'milliseconds')
                if time_unit == 'frames':
                    start_frame = int(start)
                    end_frame = int(end)
                elif time_unit == 'seconds':
                    start_frame = vdh.millisecond_to_framenum(
                        video_doc, int(float(start) * 1000))
                    end_frame = vdh.millisecond_to_framenum(
                        video_doc, int(float(end) * 1000))
                else:
                    start_frame = vdh.millisecond_to_framenum(
                        video_doc, int(start))
                    end_frame = vdh.millisecond_to_framenum(
                        video_doc, int(end))
            else:
                # Resolve from target TimePoints
                targets = timeframe.get_property('targets')
                if not targets:
                    self.logger.warning(
                        f"No start/end or targets for "
                        f"{timeframe.long_id}, skipping")
                    continue
                tp_ms = [ms for tp_id in targets
                         if (ms := get_timepoint_ms(tp_id)) is not None]
                if not tp_ms:
                    self.logger.warning(
                        f"Could not resolve targets for "
                        f"{timeframe.long_id}, skipping")
                    continue
                start_frame = vdh.millisecond_to_framenum(
                    video_doc, int(min(tp_ms)))
                end_frame = vdh.millisecond_to_framenum(
                    video_doc, int(max(tp_ms)))

            # Sample one frame per second
            step = max(1, round(video_fps))
            frame_numbers = list(range(start_frame, end_frame + 1, step))

            if not frame_numbers:
                self.logger.warning(
                    f"No frames for timeframe {timeframe.long_id}")
                continue

            self.logger.info(
                f"Extracting {len(frame_numbers)} frames from "
                f"{timeframe.long_id} (frames {start_frame}-{end_frame})")

            images = vdh.extract_frames_as_images(
                video_doc, frame_numbers, as_PIL=True)

            # Phase 1: OCR each frame, creating per-frame annotations
            ocr_results = []
            for i, image in enumerate(
                    tqdm.tqdm(images, desc="OCR", leave=False)):
                try:
                    result = self.vlm_image(image, ocr_prompt, max_new_tokens)
                    self.logger.debug(
                        f"Frame {frame_numbers[i]}: {result[:100]}...")
                except Exception as e:
                    self.logger.error(
                        f"OCR error on frame {frame_numbers[i]}: {e}")
                    continue

                ocr_results.append(result)

                # TimePoint for this frame
                tp = new_view.new_annotation(AnnotationTypes.TimePoint)
                tp.add_property("timePoint", frame_numbers[i])

                # TextDocument with raw OCR result
                td = new_view.new_textdocument(
                    text=result,
                    document=video_doc.id,
                    origin=timeframe.long_id,
                    provenance='derived',
                    mime='text/plain'
                )

                # Alignment: TimePoint -> TextDocument
                al = new_view.new_annotation(AnnotationTypes.Alignment)
                al.add_property("source", tp.long_id)
                al.add_property("target", td.long_id)

            if not ocr_results:
                self.logger.warning(
                    f"No OCR results for {timeframe.long_id}")
                continue

            # Phase 2: Deduplicate via text-only LLM call
            combined = "\n---\n".join(ocr_results)
            dedup_input = f"{dedup_prompt}\n\nOCR Results:\n{combined}"
            self.logger.info(
                f"Deduplicating {len(ocr_results)} OCR results")
            try:
                deduplicated = self.vlm_text(dedup_input, max_new_tokens=1024)
            except Exception as e:
                self.logger.error(f"Deduplication error: {e}")
                deduplicated = combined

            # Final TextDocument with structured JSON credits
            text_doc = new_view.new_textdocument(
                text=deduplicated,
                document=video_doc.id,
                origin=timeframe.long_id,
                provenance='derived',
                mime='application/json'
            )

            # Alignment: origin TimeFrame -> final TextDocument
            alignment = new_view.new_annotation(AnnotationTypes.Alignment)
            alignment.add_property("source", timeframe.long_id)
            alignment.add_property("target", text_doc.long_id)

        return mmif


def get_app():
    return CreditsOcr()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", action="store", default="5000",
                        help="set port to listen")
    parser.add_argument("--production", action="store_true",
                        help="run gunicorn server")
    parsed_args = parser.parse_args()
    app = CreditsOcr()
    http_app = Restifier(app, port=int(parsed_args.port))
    if parsed_args.production:
        http_app.serve_production()
    else:
        app.logger.setLevel(logging.DEBUG)
        http_app.run()
