import json
import logging
import os
import re
import subprocess
import time
from datetime import timedelta
from types import SimpleNamespace

from dotenv import find_dotenv, load_dotenv
import srt

from . import utils
from .transcribe import Transcribe
from .cut import Cutter

env_path = find_dotenv()
if env_path:
    load_dotenv(env_path)
    logging.info(f"Loaded .env from {env_path}")
else:
    logging.warning("No .env file found")


class LLMClient:
    def __init__(self, api_key=None, base_url=None, model="deepseek-v4-pro"):
        self.model = model
        api_key = api_key or os.environ.get("OPENAI_API_KEY")
        base_url = base_url or os.environ.get("OPENAI_BASE_URL")
        masked = api_key[:8] + "..." if api_key else "None"
        logging.info(f"LLM api_key={masked}, base_url={base_url}")
        if not api_key:
            raise Exception(
                "OPENAI_API_KEY is not set. Set via --llm-api-key or OPENAI_API_KEY env var."
            )
        try:
            from openai import OpenAI
        except ImportError:
            raise Exception("openai package required. Install: pip install openai")
        self.client = OpenAI(api_key=api_key, base_url=base_url)

    def chat(self, system_prompt, user_prompt, temperature=0.3, json_output=True):
        for attempt in range(3):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=temperature,
                )
                content = response.choices[0].message.content
                if json_output:
                    return self._parse_json(content)
                return content
            except json.JSONDecodeError as e:
                logging.warning(
                    f"LLM JSON parse attempt {attempt+1}/3: {e}"
                )
                if attempt < 2:
                    time.sleep(2**attempt)
                else:
                    raise
            except Exception as e:
                logging.warning(
                    f"LLM API attempt {attempt+1}/3: {e}"
                )
                if attempt < 2:
                    time.sleep(2**attempt)
                else:
                    raise

    def _parse_json(self, content):
        content = content.strip()
        m = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", content, re.DOTALL)
        if m:
            return json.loads(m.group(1))
        m = re.search(r"\{.*\}", content, re.DOTALL)
        if m:
            return json.loads(m.group(0))
        return json.loads(content)


FILTER_SYSTEM_PROMPT = """你是一个专业的视频剪辑助手。输入包含两部分：对全文的「故事理解」和「字幕原文」。
请你基于故事理解，判断每句话是否值得保留。
取舍流程（按顺序执行）：
第1步 — 分组：把表达同一层意思的句子归为"同义组"。
  例如："早就不挤" / "早就不会再去挤苦逼的留学签" / "不会再去挤苦逼的留学签" → 同组
  例如：不完整版"同时给自己留足" / 完整版"同时给自己留足长期的发展规划空间" → 同组
第2步 — 每组选最优：从同义组中只保留表述最完整、最流畅的那一句，其余删除。
  完整 > 不完整；有铺垫有结论 > 只有半句。
第3步 — 保留独特的句子：如果一句话表达了前面所有句子都没有的独立信息点（新论据、新角度、新数据），必须保留。
第4步 — 删除无价值内容：
  - 纯静音标记（No Speech）
  - 整句只有"嗯""啊"等语气词
  - 明确拍废的："算了重录"、"重新说一遍"
  - 脱离叙事的评价：不提供新信息的主观感叹或评价（如"这其实挺low的"、"说实话有点好笑"），这些对观众理解主题无帮助
第5步 — 二次审视：做完取舍后，对照故事理解中的"关键论点"逐条检查：
  - 每个论点是否有足够的保留句子支撑？
  - 如果某个论点完全没有对应的保留句子，必须重新从 cut 中找回支撑该论点的句子
结构约束（极其重要）：
  - 结构标注中标记的每个结构层（开头/正文/高潮/结尾）必须至少保留 2 句以上
  - 高潮层和结尾层不可被删空
输出必须是严格的JSON：{"keep": [编号], "cut": [编号]}
所有编号必须且只能出现在keep或cut中，不要遗漏任何编号。"""


REFINE_SYSTEM_PROMPT = """你是一个专业的中文字幕校对员。输入包含「故事理解」和「字幕原文」，请基于全文语义修正语音识别错误。
修正规则：
1. 语义纠错（最重要）：结合全文上下文，修复语音识别导致的错误——
   - 同音/近音错字：如"连线"→"年限"（上下文是毕业+访学）、"可供"→"可攻"、"可扯"→"可守"（成语"进可攻退可守"）
   - 如果某句话在上下文中语义不通，主动根据上下文推断正确的字
2. 常见错别字纠正（如 "在"→"再"、"的"→"地"、"象"→"像"）
3. 不通顺的语序微调，使表达更流畅自然
4. 删除句子开头的残余口水词（如开头的"然后"、"就是"、"那个"、"这个"）
5. 补全明显缺失的标点符号
不修改：
1. 原文的语义和实质内容
2. 口语化的表达风格和语气
3. 确认为正确的专业术语
输入格式：
【故事理解】主题 + 关键论点
【字幕原文】每行 "编号: 内容"
输出必须是严格的JSON：{"编号": "修正后文本", ...}
只输出实际需要修改的句子，不需要修改的句子不要包含在输出中。"""


HIGHLIGHT_SYSTEM_PROMPT = """你是一个视频内容分析助手。请从以下字幕中识别重点内容和提示音时机。
重点句子（highlight）：
1. 核心观点、结论性表述
2. 数据、事实、具体案例
3. 金句、情感共鸣点
4. 对观众有实际价值的 actionable 信息
提示音"叮"（ding）时机：
1. 观点转折处（出现"但是"、"然而"、"可是"、"不过"、"反过来" 等转折词时，标记转折前一句）
2. 重要结论被引出前
3. 严格控制：每10-15句最多1个ding，整段最多3个
输入是编号|时间戳|内容。
输出必须是严格的JSON：{"highlight": [编号], "ding": [编号]}
宁缺毋滥，不确定的不要标记。"""


UNDERSTAND_PROMPT = """你是一个视频内容分析师。请阅读以下视频字幕，还原说话人想表达的完整故事。
请从以下角度分析：
1. 核心主题：说话人想传达的中心思想是什么？
2. 故事线：内容的逻辑推进路径是怎样的？（开头 → 展开 → 高潮 → 结尾）
3. 关键论点：有哪些支撑核心主题的关键论据？
4. 修辞手法：说话人用了哪些强调、重复、递进等表达技巧？
5. 情绪节奏：哪些地方是铺垫、过渡，哪些地方是重点强调？
6. 口误修正：说话人说了半截话又重说完整版的地方（如"A..."后面跟"A完整版"），标注前句为后句的"不完整版"
7. 结构归类：将每句话归类到叙事结构的一个层次（开头/正文/高潮/结尾），每个编号必须归属且只归属一个结构层
8. 冗余标注：标注"不属于任何叙事层、且不提供新信息"的废话句子（如自言自语、"这其实挺low的"等主观评价）
输入是全部字幕句子，每行格式为 "编号|时间戳|内容"。
输出JSON格式：{"theme": "核心主题", "storyline": "故事线路径", "key_points": ["论点1", "论点2"], "techniques": "修辞手法描述", "structure": {"opening": [编号], "body": [编号], "climax": [编号], "ending": [编号]}, "corrections": {"完整版编号": ["不完整前句编号"]}, "noise": [编号]}"""


class LLMFilter:
    def __init__(self, client):
        self.client = client

    def run(self, subtitles, lang="zh"):
        lines = []
        for sub in subtitles:
            lines.append(
                f"{sub.index}|{srt.timedelta_to_srt_timestamp(sub.start)}|{sub.content}"
            )
        full_text = "\n".join(lines)

        # Pass 1: Understand the story
        logging.info(f"  [Pass 1] 理解全文故事结构...")
        understanding = self.client.chat(UNDERSTAND_PROMPT, full_text)
        logging.info(f"  核心主题: {understanding.get('theme', 'N/A')}")
        storyline = understanding.get("storyline", "")
        if storyline:
            logging.info(f"  故事线: {storyline}")
        key_points = understanding.get("key_points", [])
        if key_points:
            for i, kp in enumerate(key_points):
                logging.info(f"  论点{i+1}: {kp}")
        structure = understanding.get("structure", {})
        if structure:
            logging.info(f"  结构: 开头={structure.get('opening')}, 正文={structure.get('body')}, 高潮={structure.get('climax')}, 结尾={structure.get('ending')}")

        corrections = understanding.get("corrections", {})
        if corrections:
            logging.info(f"  口误修正: {json.dumps(corrections, ensure_ascii=False)}")
        noise = understanding.get("noise", [])
        if noise:
            logging.info(f"  冗余标记: {noise}")

        # Pass 2: Filter with understanding as context
        logging.info(f"  [Pass 2] 基于故事理解做取舍...")
        filter_input = (
            f"【故事理解】\n"
            f"主题: {understanding.get('theme', '')}\n"
            f"故事线: {understanding.get('storyline', '')}\n"
            f"关键论点: {json.dumps(understanding.get('key_points', []), ensure_ascii=False)}\n"
            f"修辞手法: {understanding.get('techniques', '')}\n"
            f"口误修正(完整版->不完整前句): {json.dumps(corrections, ensure_ascii=False)}\n"
            f"冗余标注(应删除的废话): {json.dumps(noise, ensure_ascii=False)}\n"
            f"结构标注: 开头={structure.get('opening')}, 正文={structure.get('body')}, 高潮={structure.get('climax')}, 结尾={structure.get('ending')}\n"
            f"\n【字幕原文】\n{full_text}"
        )
        result = self.client.chat(FILTER_SYSTEM_PROMPT, filter_input)
        return {
            "keep": result.get("keep", []),
            "cut": result.get("cut", []),
        }, understanding


class LLMRefiner:
    def __init__(self, client):
        self.client = client

    def run(self, subtitles, understanding=None):
        lines = []
        for sub in subtitles:
            lines.append(f"{sub.index}: {sub.content}")
        subtitle_text = "\n".join(lines)

        if understanding:
            refine_input = (
                f"【故事理解】\n"
                f"主题: {understanding.get('theme', '')}\n"
                f"关键论点: {json.dumps(understanding.get('key_points', []), ensure_ascii=False)}\n"
                f"\n【字幕原文】\n{subtitle_text}"
            )
        else:
            refine_input = subtitle_text

        logging.info(f"  Refining {len(subtitles)} sentences...")
        result = self.client.chat(REFINE_SYSTEM_PROMPT, refine_input)
        corrections = {}
        for key, value in result.items():
            corrections[int(key)] = value
        return corrections


class LLMHighlighter:
    def __init__(self, client):
        self.client = client

    def run(self, subtitles):
        lines = []
        for sub in subtitles:
            lines.append(
                f"{sub.index}|{srt.timedelta_to_srt_timestamp(sub.start)}|{sub.content}"
            )
        user_prompt = "\n".join(lines)

        logging.info(f"  Analyzing highlights in {len(subtitles)} sentences...")
        result = self.client.chat(HIGHLIGHT_SYSTEM_PROMPT, user_prompt)
        return {
            "highlight": result.get("highlight", []),
            "ding": result.get("ding", []),
        }


class LLMPipeline:
    def __init__(self, args):
        self.args = args

    def run(self):
        logging.info("=" * 50)
        logging.info("LLM Pipeline: 智能剪辑流水线")
        logging.info("=" * 50)

        inputs = self.args.inputs
        if not inputs:
            logging.fatal("No input file provided")
            return

        video_path = inputs[0]
        base_name, _ = os.path.splitext(video_path)
        srt_path = base_name + ".srt"
        md_path = base_name + ".md"

        # Step 1: Transcribe
        if self._needs_transcribe(video_path, srt_path):
            logging.info(f"[1/5] 语音转录中...")
            transcribe_args = SimpleNamespace(
                inputs=[video_path],
                whisper_model=self.args.whisper_model,
                whisper_mode=self.args.whisper_mode,
                lang=self.args.lang,
                prompt=self.args.prompt,
                vad=self.args.vad,
                force=self.args.force,
                encoding=self.args.encoding,
                device=self.args.device,
                openai_rpm=getattr(self.args, "openai_rpm", 3),
            )
            Transcribe(transcribe_args).run()
        else:
            logging.info(f"[1/5] 跳过转录（非视频/音频文件）")

        # Load subtitles
        if not os.path.exists(srt_path):
            logging.fatal(f"字幕文件不存在: {srt_path}")
            return

        with open(srt_path, encoding=self.args.encoding) as f:
            subs = list(srt.parse(f.read()))
        logging.info(f"  加载了 {len(subs)} 条字幕")

        # Step 2: LLM Filter
        logging.info(f"[2/5] LLM 筛选（去口水/重复/无效停顿）...")
        client = LLMClient(
            api_key=getattr(self.args, "llm_api_key", None),
            base_url=getattr(self.args, "llm_base_url", None),
            model=self.args.llm_model,
        )

        filter_result, understanding = LLMFilter(client).run(subs, lang=self.args.lang)
        keep_ids = set(filter_result.get("keep", []))
        cut_ids = set(filter_result.get("cut", []))

        fallback_ids = {sub.index for sub in subs}
        ids_in_result = keep_ids | cut_ids
        missing_ids = fallback_ids - ids_in_result
        if missing_ids:
            logging.warning(
                f"  LLM 未返回 {len(missing_ids)} 条句子的判断，默认保留"
            )
            keep_ids |= missing_ids

        logging.info(
            f"  保留 {len(keep_ids)} 句，删除 {len(cut_ids)} 句"
        )

        kept_subs = [s for s in subs if s.index in keep_ids]
        kept_subs.sort(key=lambda x: x.start)

        # Step 3: LLM Refine
        logging.info(f"[3/5] LLM 精修字幕（纠错+通顺微调）...")
        corrections = LLMRefiner(client).run(kept_subs, understanding)
        logging.info(f"  修正了 {len(corrections)} 条字幕")

        for sub in kept_subs:
            if sub.index in corrections:
                sub.content = corrections[sub.index]

        # Step 4: LLM Highlight
        logging.info(f"[4/5] LLM 标注重点...")
        highlights = LLMHighlighter(client).run(kept_subs)
        logging.info(
            f"  重点句 {len(highlights['highlight'])} 个, "
            f"提示音 {len(highlights['ding'])} 个"
        )

        # Generate output files
        cleaned_srt = base_name + "_cleaned.srt"
        cleaned_md = base_name + "_cleaned.md"
        highlights_json = base_name + "_highlights.json"

        self._write_cleaned_srt(kept_subs, cleaned_srt)
        self._write_cleaned_md(kept_subs, cleaned_md, video_path, cleaned_srt)
        self._write_highlights_json(highlights, highlights_json)

        logging.info(f"  输出文件:")
        logging.info(f"    {cleaned_srt}")
        logging.info(f"    {cleaned_md}")
        logging.info(f"    {highlights_json}")

        # Step 5: Cut
        logging.info(f"[5/6] 裁剪视频...")
        cut_args = SimpleNamespace(
            inputs=[video_path, cleaned_srt, cleaned_md],
            encoding=self.args.encoding,
            bitrate=self.args.bitrate,
            force=self.args.force,
        )
        Cutter(cut_args).run()

        # Step 6: Recalc timestamps + Burn subtitles
        cut_video = utils.change_ext(utils.add_cut(video_path), "mp4")
        final_video = base_name + "_final.mp4"
        logging.info(f"[6/6] 合成字幕...")
        if os.path.exists(cut_video):
            adjusted_srt = base_name + "_adjusted.srt"
            adjusted_subs = self._recalc_timestamps(kept_subs)
            self._write_cleaned_srt(adjusted_subs, adjusted_srt)
            self._burn_subtitles(cut_video, adjusted_srt, final_video)
        else:
            logging.warning(f"  裁剪视频不存在: {cut_video}")

        # Step 7: Summary
        self._print_summary(kept_subs, highlights, base_name, video_path, final_video)

    def _recalc_timestamps(self, kept_subs):
        subs = sorted(kept_subs, key=lambda x: x.start)
        # Build segments (same logic as Cutter, merge gaps < 0.5s)
        segments = []
        for sub in subs:
            s = sub.start.total_seconds()
            e = sub.end.total_seconds()
            if not segments:
                segments.append({"start": s, "end": e})
            elif s - segments[-1]["end"] < 0.5:
                segments[-1]["end"] = max(segments[-1]["end"], e)
            else:
                segments.append({"start": s, "end": e})

        # Map original start -> cut time offset
        orig_to_cut = {}
        offset = 0.0
        for seg in segments:
            orig_to_cut[seg["start"]] = offset
            offset += seg["end"] - seg["start"]

        def cut_time(orig_sec):
            for seg_start, cut_start in orig_to_cut.items():
                for s in segments:
                    if s["start"] == seg_start:
                        seg_end = s["end"]
                        break
                if seg_start <= orig_sec <= seg_end:
                    return cut_start + (orig_sec - seg_start)
            return orig_sec

        adjusted = []
        for sub in subs:
            ns = cut_time(sub.start.total_seconds())
            ne = cut_time(sub.end.total_seconds())
            adjusted.append(
                srt.Subtitle(
                    index=sub.index,
                    start=timedelta(seconds=ns),
                    end=timedelta(seconds=ne),
                    content=sub.content,
                )
            )
        return adjusted

    def _needs_transcribe(self, video_path, srt_path):
        if not os.path.exists(video_path):
            return False
        if not (utils.is_video(video_path) or utils.is_audio(video_path)):
            return False
        return not os.path.exists(srt_path) or self.args.force

    def _write_cleaned_srt(self, subs, output_path):
        with open(output_path, "w", encoding=self.args.encoding) as f:
            f.write(srt.compose(subs, reindex=False))

    def _write_cleaned_md(self, kept_subs, md_path, video_path, srt_path):
        md = utils.MD(md_path, self.args.encoding)
        md.clear()
        md.add_done_editing(True)
        md.add_video(os.path.basename(video_path))
        md.add(
            f"\n[LLM Cleaned] Text from [{os.path.basename(srt_path)}]({os.path.basename(srt_path)}).\n\n"
        )

        for s in kept_subs:
            sec = s.start.seconds
            pre = f"[{s.index},{sec // 60:02d}:{sec % 60:02d}]"
            md.add_task(True, f"{pre:11} {s.content.strip()}")
        md.write()

    def _write_highlights_json(self, highlights, output_path):
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(highlights, f, ensure_ascii=False, indent=2)

    def _burn_subtitles(self, video_path, srt_path, output_path):
        srt_fixed = srt_path.replace("\\", "/").replace(":", "\\:")
        vf = (
            f"subtitles='{srt_fixed}'"
            ":force_style='FontSize=12,Alignment=2,Outline=1,Shadow=1,"
            "MarginV=60,BorderStyle=1,OutlineColour=&H000000,"
            "PrimaryColour=&H00FFFFFF'"
        )
        cmd = [
            "ffmpeg", "-y",
            "-i", video_path,
            "-vf", vf,
            "-c:a", "copy",
            output_path,
        ]
        logging.info(f"  FFmpeg 字幕合成中...")
        try:
            subprocess.run(cmd, check=True, capture_output=True)
            logging.info(f"  字幕已合成: {output_path}")
        except subprocess.CalledProcessError as e:
            stderr = e.stderr.decode(errors="replace")
            if "Permission denied" in stderr and self.args.force:
                alt = output_path.replace("_final.mp4", f"_final_{int(time.time())}.mp4")
                logging.warning(f"  {output_path} 被占用，写入备用路径: {alt}")
                cmd[-1] = alt
                subprocess.run(cmd, check=True, capture_output=True)
                logging.info(f"  字幕已合成: {alt}")
            else:
                logging.error(f"  FFmpeg 合成失败: {stderr[-500:]}")
                raise
        except FileNotFoundError:
            logging.error(f"  ffmpeg 未找到，请确保已安装 ffmpeg 并加入 PATH")
            raise

    def _print_summary(self, kept_subs, highlights, base_name, video_path, final_video):
        logging.info("\n" + "=" * 50)
        logging.info("剪辑摘要")
        logging.info("=" * 50)

        duration = sum(
            (s.end.total_seconds() - s.start.total_seconds()) for s in kept_subs
        )
        logging.info(f"保留时长: {duration:.0f} 秒 ({duration/60:.1f} 分钟)")
        logging.info(f"保留句数: {len(kept_subs)} 句")

        if highlights["highlight"]:
            logging.info(f"\n重点句:")
            for idx in highlights["highlight"]:
                for s in kept_subs:
                    if s.index == idx:
                        ts = srt.timedelta_to_srt_timestamp(s.start)
                        logging.info(f"  [{ts}] {s.content}")
                        break

        if highlights["ding"]:
            logging.info(f"\n提示音时机:")
            for idx in highlights["ding"]:
                for s in kept_subs:
                    if s.index == idx:
                        ts = srt.timedelta_to_srt_timestamp(s.start)
                        logging.info(f"  [{ts}] {s.content}")
                        break

        logging.info(f"\n最终视频: {final_video}")
