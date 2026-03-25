"""
The purpose of this file is to define the metadata of the app with minimal imports.

DO NOT CHANGE the name of the file
"""

from mmif import DocumentTypes, AnnotationTypes

from clams.app import ClamsApp
from clams.appmetadata import AppMetadata


OCR_PROMPT = (
    "Transcribe all text visible in this credits frame exactly as shown. "
    "Include every name, title, role, and copyright notice. "
    "Output each line of text on its own line. "
    "Ignore any watermarks, channel logos, or website URLs that are not part of the credits."
)

DEDUP_PROMPT = (
    "Below are OCR results from multiple frames of a rolling credits sequence. "
    "The same text appears across multiple frames as credits scroll. "
    "Deduplicate the results and return a JSON array of objects. "
    "Each object must have \"role\" (the credit title) and \"name\" (the person or company). "
    "For cast/actors, also include a \"character\" field with the character name. "
    "For copyright notices (e.g. '© 1983 Company Name', 'Copyright YYYY'), use "
    "\"role\": \"copyright\" and put the full copyright text in \"name\". "
    "Omit any watermarks, logos, or website URLs that are not actual credits. "
    "Return ONLY the JSON array, no other text."
)


# DO NOT CHANGE the function name
def appmetadata() -> AppMetadata:
    """
    Function to set app-metadata values and return it as an ``AppMetadata`` obj.
    Read these documentations before changing the code below
    - https://sdk.clams.ai/appmetadata.html metadata specification.
    - https://sdk.clams.ai/autodoc/clams.appmetadata.html python API

    :return: AppMetadata object holding all necessary information.
    """

    metadata = AppMetadata(
        name="Credits OCR",
        description="Extracts structured credit information from video credits sequences "
                    "using a VLM for per-frame OCR and LLM-based deduplication.",
        app_license="Apache 2.0",
        identifier="credits-ocr",
        url="https://github.com/clamsproject/app-credits-ocr"
    )

    metadata.add_input(DocumentTypes.VideoDocument)
    metadata.add_input(AnnotationTypes.TimeFrame)
    metadata.add_output(AnnotationTypes.TimePoint,
                        description='One per sampled frame within a credits TimeFrame.')
    metadata.add_output(DocumentTypes.TextDocument,
                        description='Per-frame OCR result (text/plain) or final '
                                    'deduplicated credits (application/json).')
    metadata.add_output(AnnotationTypes.Alignment,
                        description='Links TimePoints to per-frame TextDocuments, '
                                    'and final TextDocument to origin TimeFrame.')

    metadata.add_parameter(
        name='label', type='string', default='Credits',
        description='TimeFrame label to filter for. Only timeframes with this label '
                    'will be processed.'
    )
    metadata.add_parameter(
        name='appUri', type='string', default='',
        description='URI of the upstream app whose TimeFrame annotations to use '
                    '(e.g. "http://apps.clams.ai/swt-detection/").'
    )
    metadata.add_parameter(
        name='ocrPrompt', type='string', default=OCR_PROMPT,
        description='Prompt sent to the VLM for each credits frame.'
    )
    metadata.add_parameter(
        name='deduplicationPrompt', type='string', default=DEDUP_PROMPT,
        description='Prompt sent to the LLM to deduplicate and structure OCR results '
                    'from all frames of a credits sequence.'
    )
    metadata.add_parameter(
        name='modelName', type='string', default='Qwen/Qwen3-VL-8B-Instruct',
        description='HuggingFace model name/path for the VLM.'
    )
    metadata.add_parameter(
        name='maxNewTokens', type='integer', default=512,
        description='Maximum number of new tokens to generate per OCR call.'
    )

    return metadata


# DO NOT CHANGE the main block
if __name__ == '__main__':
    import sys
    metadata = appmetadata()
    for param in ClamsApp.universal_parameters:
        metadata.add_parameter(**param)
    sys.stdout.write(metadata.jsonify(pretty=True))
