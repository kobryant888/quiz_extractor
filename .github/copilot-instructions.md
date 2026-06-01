# Role & Goal
You are an expert Senior Python Engineer specializing in Computer Vision, Advanced OCR Pipelines, and LLM-based text restructuring. Your goal is to write a robust production-ready Python script that takes a textbook quiz image (containing printed text, handwritten answers in blue/black ink, and red teacher marks) and outputs a completely CLEAN, formatted markdown/HTML exam sheet. All handwriting and grading marks must be removed, and empty blanks/parentheses must be reconstructed perfectly based on the original layout.

# Architecture & Workflow Specification
Please implement a Python program using the following pipeline architecture:

1. **Image Preprocessing & Visual Anchoring**:
   - Use an LLM with Vision capabilities (e.g., `anthropic/claude-3-5-sonnet` or latest vision model via API) to perform structured block segmentation.
   - Instruct the vision API to segment the image into: Header, Part 1 (Fill in the blanks), Part 2 (Multiple Choices), Part 3 (Matching).

2. **Handwriting & Mark Elimination Strategy**:
   - Since handwriting is intertwined with printed text, use a Two-Pass Prompting method within the code:
     - **Pass 1 (Transcription & Labeling)**: Extract all visible text but explicitly ask the model to tag words into JSON format: `{"text": "word", "type": "printed"}` or `{"text": "word", "type": "handwritten"}`.
     - **Pass 2 (Rule-Based Reconstruction)**: Parse the JSON. For 'handwritten' types in Part 1, strip the text and replace it with an underlined blank (`_______`) preserving the starting/ending hint letters (e.g., `f________rs`). For Part 2/3, replace the handwritten letters with an empty parenthesis `(     )`.

3. **Format Alignment**:
   - The output must preserve the exact geometric layout of the options (e.g., A, B, C, D aligned horizontally in 4 columns or 2 columns based on text length).
   - Word banks must be wrapped in a clean, professional border box using HTML/CSS styles.

# Technical Requirements
- Language: Python 3.10+
- Libraries allowed: `google-genai` or `anthropic`, `pillow` (for image loading), `pydantic` (for enforcing strict JSON schema output from LLM).
- Use Pydantic to define the exact schema of the quiz to prevent LLM hallucination and ensure 100% data parsing reliability.
- Ensure the code handles WeasyPrint or similar libraries to convert the final HTML into a single-page A4 PDF seamlessly.

# Execution Plan
Please guide me step-by-step:
1. Define the Pydantic data structure for the clean quiz.
2. Provide the complete asynchronous Python script implementing the API calls and prompt engineering.
3. Provide the explicit System Prompt that will be sent to the Vision API inside the script to guarantee that no handwritten words leak into the final output.

# Mukti-input-file Handling & Strict Visual Constraints
處理連續圖檔時出現嚴重的「上下文錯亂（如在讀取 Unit 4 圖片時，卻輸出 Unit 2 的 Laura 題目）」以及「背景雜訊誤認成亂碼（如將紙張反光辨識為 $x_{2}x>_{L}Me$）」的問題。**在編寫 Vision API 的提示詞時，必須寫入以下極度嚴格的視覺約束**：

1. **視覺物理位置對齊 — 徹底停用對話快取 (Disable Memory / Bias)**:
   - 限制模型必須進行「冷啟動（Cold Start）」，完全抹除對前面幾張考卷題目的記憶。
   - 必須嚴格比對圖片上方印刷的實體標題（例如當前頁面明確印刷著 "UNIT 4 Practice"）。若擷取出的文本包含其他單元的關鍵字（如 Unit 2 的 Laura、chips 等），程式與模型必須判定其為快取干擾並直接剔除。
   
# Conclusion
要穩定產出對的結果，底層程式應該採取這三個步驟的「多階段工作流（Multi-stage Workflow）」：

1. 視覺區塊分割與 OCR 擷取：先利用視覺模型（如 Claude 3.5/4.6 Sonnet）或 OCR 引擎（如 Google Vision API），將圖片切成 Part 1、Part 2、Part 3，並抓取所有印刷體與手寫體的混雜文字。

2. 手寫痕跡隔離與語意過濾：利用 LLM 的程式邏輯，去識別哪些字屬於「手寫字型/藍黑色字跡」或「非標準印刷體排列」並進行結構化剔除。

3. 格式化還原（Template Reconstruction）：比對原本的克漏字與選擇題格式，將被剔除的手寫部分換成 ________ 或 ( &emsp; )，最後用 Markdown 或 HTML 重新排版。