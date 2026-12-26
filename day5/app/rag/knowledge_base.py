"""
知识库管理
支持两种方式：
1. 手动添加（写在代码里）
2. 从目录加载（读取 .txt / .md / .docx / .pdf 文件）
"""
import os
from typing import List
from app.config import config


def _is_skippable_line(line: str) -> bool:
    """判断一行是否需要跳过（分类标题、空行、md 元信息等）"""
    line = line.strip()
    if not line:
        return True
    # 跳过【手机】【笔记本】这类分类标题
    if line.startswith("【") and line.endswith("】"):
        return True
    # 跳过 markdown 标题（# 一级、## 二级 等）
    if line.startswith("#"):
        return True
    return False


class KnowledgeBase:
    """知识库管理类"""

    def __init__(self, kb_dir: str = None):
        """
        初始化

        Args:
            kb_dir: 知识库目录路径，默认从 config 读取
        """
        self.kb_dir = kb_dir or config.KNOWLEDGE_BASE_DIR
        self.documents: List[str] = []
        self.sources: List[str] = []
        self.embeddings = None

    # ============================================
    # 方式1：手动添加（上午已有）
    # ============================================
    def add_documents(self, docs: List[str], source: str = "手动添加"):
        """手动添加文档，并记录来源"""
        self.documents.extend(docs)
        self.sources.extend([source] * len(docs))

    # ============================================
    # 方式2：从目录加载（支持 txt / md / docx / pdf）
    # ============================================
    def load_from_directory(self) -> int:
        """
        从目录加载所有支持的文档文件

        Returns:
            加载的文档数量
        """
        if not os.path.exists(self.kb_dir):
            print(f"⚠️ 知识库目录不存在：{self.kb_dir}")
            return 0

        loaded_count = 0

        for filename in os.listdir(self.kb_dir):
            filepath = os.path.join(self.kb_dir, filename)
            if not os.path.isfile(filepath):
                continue

            try:
                # 兼容没有扩展名的纯文本知识文件（如 faq、产品手册）
                if filename.endswith(('.txt', '.md')) or not os.path.splitext(filename)[1]:
                    count = self._load_text_file(filepath)
                elif filename.endswith('.docx'):
                    count = self._load_docx_file(filepath)
                elif filename.endswith('.pdf'):
                    count = self._load_pdf_file(filepath)
                else:
                    continue

                loaded_count += count
                print(f"✅ 已加载：{filename}（{count} 条）")
            except Exception as e:
                print(f"❌ 加载失败：{filename} - {str(e)}")

        print(f"\n📚 共加载 {loaded_count} 条知识")
        return loaded_count

    def _load_text_file(self, filepath: str) -> int:
        """读取纯文本文件（.txt / .md），按行拆分，跳过标题行"""
        with open(filepath, 'r', encoding='utf-8') as f:
            lines = [line.strip() for line in f if not _is_skippable_line(line)]
        source = os.path.basename(filepath)
        self.documents.extend(lines)
        self.sources.extend([source] * len(lines))
        return len(lines)

    def _load_docx_file(self, filepath: str) -> int:
        """读取 Word 文档（.docx），按段落拆分"""
        from docx import Document
        doc = Document(filepath)
        paragraphs = [p.text.strip() for p in doc.paragraphs if not _is_skippable_line(p.text)]
        source = os.path.basename(filepath)
        self.documents.extend(paragraphs)
        self.sources.extend([source] * len(paragraphs))
        return len(paragraphs)

    def _load_pdf_file(self, filepath: str) -> int:
        """读取 PDF 文档（.pdf），按页拆分"""
        from pypdf import PdfReader
        reader = PdfReader(filepath)
        pages = []
        for page in reader.pages:
            text = page.extract_text() or ""
            text = text.strip()
            if text:
                pages.append(text)
        source = os.path.basename(filepath)
        self.documents.extend(pages)
        self.sources.extend([source] * len(pages))
        return len(pages)

    # ============================================
    # 通用方法（不变）
    # ============================================
    def set_embeddings(self, embeddings):
        """设置向量"""
        self.embeddings = embeddings

    def get_all(self) -> List[str]:
        """获取所有文档"""
        return self.documents

    def get_sources(self) -> List[str]:
        """获取所有文档对应的来源文件名"""
        return self.sources

    def size(self) -> int:
        """文档数量"""
        return len(self.documents)