import torch
from transformers import DistilBertTokenizer
import torch.nn as nn
from transformers import DistilBertModel


class SentenceEndRegressor(nn.Module):
    def __init__(self):
        super().__init__()
        self.bert = DistilBertModel.from_pretrained("distilbert-base-uncased")
        self.regressor = nn.Sequential(
            nn.Linear(self.bert.config.hidden_size, 1),
            nn.Sigmoid()
        )

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls_token = outputs.last_hidden_state[:, 0]  # 取 [CLS] 向量
        return self.regressor(cls_token).squeeze(1)


class SentenceEndPredictor:
    def __init__(self, model_path, tokenizer_name="distilbert-base-uncased", max_length=64):
        """
        初始化推理类，加载模型和tokenizer。

        :param model_path: 训练好的模型路径
        :param tokenizer_name: tokenizer名称或路径
        :param max_length: 输入文本的最大长度
        """
        self.model_path = model_path
        self.tokenizer = DistilBertTokenizer.from_pretrained(tokenizer_name)
        self.model = SentenceEndRegressor()  # 根据你的模型定义
        self.model.load_state_dict(torch.load(self.model_path, map_location=torch.device('cpu')), )
        self.model.eval()  # 设置为评估模式
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.max_length = max_length

    def predict(self, sentences):
        """
        预测一组句子的置信度。

        :param sentences: 一个句子列表
        :return: 置信度的列表
        """
        with torch.no_grad():  # 关闭梯度计算，提高推理效率
            inputs = self.tokenizer(sentences, return_tensors="pt", padding=True, truncation=True,
                                    max_length=self.max_length).to(self.device)
            preds = self.model(inputs["input_ids"], inputs["attention_mask"])
            return [score.item() for score in preds]

    def infer_single_sentence(self, sentence):
        """
        预测单个句子的置信度。

        :param sentence: 输入的单个句子
        :return: 该句子的置信度
        """
        return self.predict([sentence])[0]


model_path = "E:\local_vad\models\SentenceEndPredictor\sentence_end_model.pt"  # 替换为你的模型路径
predictor = SentenceEndPredictor(model_path)
predictor.predict("我想查一下快递")
# 使用示例
if __name__ == "__main__":
    # 测试推理
    test_sentences = [
        "我想查一下快递",
        "你帮我查一下",
        "地址是北京市朝阳区",
        "好的我稍后处理",
        "你然后"
    ]

    results = predictor.predict(test_sentences)
    for sent, score in zip(test_sentences, results):
        print(f"句子: {sent} → 置信度: {score:.2f}")
