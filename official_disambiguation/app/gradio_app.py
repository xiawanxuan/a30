import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import gradio as gr
import torch

from official_disambiguation.config import config
from official_disambiguation.data.knowledge_base import KnowledgeBase
from official_disambiguation.data.preprocess import generate_dummy_data
from official_disambiguation.inference.predictor import DisambiguationPredictor


class GradioApp:
    def __init__(
        self,
        model_path: str,
        knowledge_base_path: str = None,
        faiss_index_path: str = None,
        faiss_id_map_path: str = None,
    ):
        self.model_path = model_path
        self.kb_path = knowledge_base_path or config.knowledge_base_path
        self.faiss_index_path = faiss_index_path or config.faiss_index_path
        self.faiss_id_map_path = faiss_id_map_path or config.faiss_id_map_path

        self.predictor = None
        self.kb = None

    def load_model(self):
        if not os.path.exists(self.model_path):
            raise gr.Error(f"Model path does not exist: {self.model_path}")

        if not os.path.exists(self.kb_path):
            data_dir = os.path.dirname(self.kb_path)
            generate_dummy_data(data_dir)

        self.kb = KnowledgeBase(self.kb_path)

        use_faiss = os.path.exists(self.faiss_index_path) and os.path.exists(self.faiss_id_map_path)

        device = "cuda" if torch.cuda.is_available() else "cpu"

        faiss_idx_path = self.faiss_index_path if use_faiss else None
        faiss_id_path = self.faiss_id_map_path if use_faiss else None

        self.predictor = DisambiguationPredictor.from_pretrained(
            model_path=self.model_path,
            knowledge_base=self.kb,
            faiss_index_path=faiss_idx_path,
            faiss_id_map_path=faiss_id_path,
            device=device,
        )

        faiss_status = "已加载" if use_faiss else "未加载"
        return f"模型加载成功！设备: {device} | 知识库: {len(self.kb)} 条 | FAISS: {faiss_status}"

    def disambiguate(self, sentence, mention, top_k, use_faiss, confidence_threshold):
        if self.predictor is None:
            return "请先加载模型！", None, None, None

        if not sentence or not mention:
            return "请输入句子和职官名！", None, None, None

        self.predictor.confidence_threshold = confidence_threshold

        result = self.predictor.predict(
            sentence=sentence,
            mention=mention,
            use_faiss=use_faiss,
            top_k=top_k,
        )

        best_pred = result["best_prediction"]

        if best_pred is None:
            summary = f"未找到候选实体。共 {result['num_candidates']} 个候选。"
            return summary, None, result, None

        status = "高于阈值" if best_pred["above_threshold"] else "低于阈值"
        summary = (
            f"最佳匹配: {best_pred['name']} (ID: {best_pred['id']})\n"
            f"置信度: {best_pred['confidence']:.4f} - {status}\n"
            f"朝代: {best_pred.get('dynasty', '未知')}\n"
            f"描述: {best_pred.get('description', '')}\n"
            f"候选总数: {result['num_candidates']} 个"
        )

        candidates_table = []
        for pred in result["predictions"]:
            candidates_table.append([
                pred["rank"],
                pred["id"],
                pred["name"],
                pred.get("dynasty", ""),
                f"{pred['confidence']:.4f}",
                "✓" if pred["above_threshold"] else "✗",
            ])

        headers = ["排名", "ID", "名称", "朝代", "置信度", "高于阈值"]

        return summary, candidates_table, result, headers

    def build_interface(self):
        with gr.Blocks(title="职官名消歧系统", theme=gr.themes.Soft()) as app:
            gr.Markdown(
                """
                # 🏛️ 职官名消歧系统

                基于 BERT 的古代职官名实体链接系统。输入句子和职官名，系统将自动链接到知识库中的对应实体。

                ## 使用说明
                1. 首先点击"加载模型"按钮
                2. 输入包含职官名的句子
                3. 输入待消歧的职官名
                4. 点击"开始消歧"查看结果
                """
            )

            with gr.Row():
                with gr.Column(scale=2):
                    model_path_input = gr.Textbox(
                        label="模型路径",
                        value=self.model_path,
                        placeholder="请输入模型路径或使用默认路径",
                    )
                    load_btn = gr.Button("📥 加载模型", variant="primary")
                    load_status = gr.Textbox(label="加载状态", interactive=False)

            with gr.Row():
                with gr.Column(scale=2):
                    sentence_input = gr.Textbox(
                        label="输入句子",
                        placeholder="例如：诸葛亮在蜀国担任丞相，辅佐刘备建立蜀汉政权。",
                        lines=3,
                        value="诸葛亮在蜀国担任丞相，辅佐刘备建立蜀汉政权。",
                    )
                    mention_input = gr.Textbox(
                        label="职官名",
                        placeholder="例如：丞相",
                        value="丞相",
                    )

                with gr.Column(scale=1):
                    top_k_slider = gr.Slider(
                        minimum=1,
                        maximum=10,
                        value=5,
                        step=1,
                        label="Top-K 候选数",
                    )
                    confidence_slider = gr.Slider(
                        minimum=0.0,
                        maximum=1.0,
                        value=0.5,
                        step=0.05,
                        label="置信度阈值",
                    )
                    use_faiss_checkbox = gr.Checkbox(
                        label="使用 FAISS 检索",
                        value=False,
                    )
                    predict_btn = gr.Button("🔍 开始消歧", variant="primary")

            with gr.Row():
                with gr.Column():
                    result_summary = gr.Textbox(
                        label="消歧结果",
                        lines=8,
                    )

            with gr.Row():
                with gr.Column():
                    result_table = gr.Dataframe(
                        label="候选列表",
                        headers=["排名", "ID", "名称", "朝代", "置信度", "高于阈值"],
                        interactive=False,
                    )

            with gr.Accordion("📚 知识库浏览", open=False):
                kb_info = gr.Textbox(label="知识库统计", interactive=False)
                kb_list = gr.Dataframe(
                    label="所有职官",
                    headers=["ID", "名称", "朝代", "品级", "描述"],
                    interactive=False,
                )
                refresh_kb_btn = gr.Button("🔄 刷新知识库")

            load_btn.click(
                fn=self.load_model,
                outputs=load_status,
            )

            predict_btn.click(
                fn=self.disambiguate,
                inputs=[
                    sentence_input,
                    mention_input,
                    top_k_slider,
                    use_faiss_checkbox,
                    confidence_slider,
                ],
                outputs=[
                    result_summary,
                    result_table,
                    gr.State(),
                    gr.State(),
                ],
            )

            def refresh_kb():
                if self.kb is None:
                    if os.path.exists(self.kb_path):
                        kb = KnowledgeBase(self.kb_path)
                    else:
                        data_dir = os.path.dirname(self.kb_path)
                        generate_dummy_data(data_dir)
                        kb = KnowledgeBase(self.kb_path)
                else:
                    kb = self.kb

                info = f"职官总数: {len(kb)}"
                data = []
                for official in kb.get_all_officials():
                    data.append([
                        official["id"],
                        official.get("name", ""),
                        official.get("dynasty", ""),
                        official.get("rank", ""),
                        official.get("description", "")[:50] + "..." if len(official.get("description", "")) > 50 else official.get("description", ""),
                    ])
                return info, data

            refresh_kb_btn.click(
                fn=refresh_kb,
                outputs=[kb_info, kb_list],
            )

            app.load(
                fn=refresh_kb,
                outputs=[kb_info, kb_list],
            )

        return app

    def launch(self, server_name=None, server_port=None):
        server_name = server_name or config.gradio_server_name
        server_port = server_port or config.gradio_server_port

        app = self.build_interface()
        app.launch(
            server_name=server_name,
            server_port=server_port,
            share=False,
        )


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Launch Gradio demo for official title disambiguation")
    parser.add_argument("--model_path", type=str, required=True, help="Path to trained model")
    parser.add_argument("--knowledge_base", type=str, default=config.knowledge_base_path, help="Path to knowledge base")
    parser.add_argument("--faiss_index", type=str, default=config.faiss_index_path, help="Path to FAISS index")
    parser.add_argument("--faiss_id_map", type=str, default=config.faiss_id_map_path, help="Path to FAISS ID map")
    parser.add_argument("--server_name", type=str, default=config.gradio_server_name, help="Server name")
    parser.add_argument("--server_port", type=int, default=config.gradio_server_port, help="Server port")
    args = parser.parse_args()

    app = GradioApp(
        model_path=args.model_path,
        knowledge_base_path=args.knowledge_base,
        faiss_index_path=args.faiss_index,
        faiss_id_map_path=args.faiss_id_map,
    )

    app.launch(
        server_name=args.server_name,
        server_port=args.server_port,
    )


if __name__ == "__main__":
    main()
