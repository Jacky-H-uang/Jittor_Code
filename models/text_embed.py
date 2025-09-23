"""
Text Features
"""
import jittor as jt
import jclip

def extract_text_tok(device,prompts, num):
    text_tok = []
    # prompts = [attr[:num] for attr in prompts]
    prompts = prompts
    for i in range(len(prompts)):
        p = prompts[i]
        text_tokens = jclip.tokenize(p).to(device) # [num_templates, length]
        text_tok.append(text_tokens)  # [attr, num_templates, length]

    return text_tok


def extract_text_fea_embed(args, prompts, jclip_model,num):
    text_fea = []
    # prompts = [attr[:num] for attr in prompts]
    prompts = prompts
    for i in range(len(prompts)):
        p = prompts[i]
        text_tokens = jclip.tokenize(p).cuda()
        with jt.no_grad():
            fea = jclip_model.encode_text(text_tokens)     # [num_templates, dim]
            # fea = jt.Var(fea.detach().cpu().numpy())
            fea = jt.mean(fea, 0, True)    # [dim]
        text_fea.append(fea)
    text_fea = jt.stack(text_fea)    # [attr, dim]

    return text_fea                     # [N , dim]




def get_text_embeddings(args, templates, classnames):

    if args.text_encoder=='CLIP': 
        '''
        ViT-L/14 768
        ViT-B/16 512
        ViT-B/32 512
        RN50 1024
        RN101 512
        RN50x4 640
        RN50x16 768
        RN50x64 1024
        ''' 
        import clip
        clip_model, _ = clip.load("ViT-B/32", device="cpu")
        clip_model.cuda()
        for params in clip_model.parameters():
            params.requires_grad_(False)
        num_temp = len(templates)
        all_text_features = []
        for c in classnames:
            prompts = [temp.format(c.replace("_", " ")) for temp in templates]
            prompts = jt.concat([clip.tokenize(p) for p in prompts]).cuda()
            text_features = clip_model.encode_text(prompts)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
            if args.is_averge_text_embed:
                text_features = text_features.mean(0, keepdim=True)
            all_text_features.append(text_features)
        all_text_features = jt.stack(tuple(all_text_features),dim=0)#C, N, 512
        print(f"Prompt ensembling (n={num_temp}, size={all_text_features.size()})")
        all_text_features = all_text_features / all_text_features.norm(dim=-1, keepdim=True)
        del clip_model

    elif args.text_encoder=='BiomedCLIP':
        from open_clip import create_model_from_pretrained, get_tokenizer
        model, preprocess = create_model_from_pretrained('hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224')
        tokenizer = get_tokenizer('hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224')
        # model, preprocess = create_model_from_pretrained('/home/hj/.cache/huggingface/hub/models--microsoft--BiomedCLIP-PubMedBERT_256-vit_base_patch16_224')
        # tokenizer = get_tokenizer('/home/hj/.cache/huggingface/hub/models--microsoft--BiomedCLIP-PubMedBERT_256-vit_base_patch16_224')
        num_temp = len(templates)
        all_text_features = []
        for c in classnames:
            prompts = [temp.format(c.replace("_", " ")) for temp in templates]
            prompts = jt.concat([tokenizer(p) for p in prompts])
            text_features = model.encode_text(prompts)
            all_text_features.append(text_features)
        all_text_features = jt.stack(tuple(all_text_features),dim=0).cuda() #C, N, 512
        print(f"Prompt ensembling (n={num_temp}, size={all_text_features.size()})")
        del model
        del tokenizer
    elif args.text_encoder=='BERT':
        from transformers import BertModel, BertTokenizer
        model_name = 'bert-base-uncased'
        tokenizer = BertTokenizer.from_pretrained(model_name)
        model = BertModel.from_pretrained(model_name)
        num_temp = len(templates)
        all_text_features = []
        for c in classnames:
            prompts = [temp.format(c.replace("_", " ")) for temp in templates]
            tokens = tokenizer(prompts, padding=True, truncation=True, return_tensors='pt')
            output = model(**tokens)
            last_hidden_state = output.last_hidden_state # N, C_o, 768
            text_features = last_hidden_state.mean(dim=1).squeeze() # N, 768
            all_text_features.append(text_features)
        all_text_features = jt.stack(tuple(all_text_features),dim=0).cuda() #C, N, 512
        print(f"Prompt ensembling (n={num_temp}, size={all_text_features.size()})")
        del model
        del tokenizer
    elif args.text_encoder=='RoBERTa':
        from transformers import AutoTokenizer, RobertaModel
        model_name = 'FacebookAI/roberta-base'
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = RobertaModel.from_pretrained(model_name)
        num_temp = len(templates)
        all_text_features = []
        for c in classnames:
            prompts = [temp.format(c.replace("_", " ")) for temp in templates]
            tokens = tokenizer(prompts, padding=True, truncation=True, return_tensors='pt')
            output = model(**tokens)
            last_hidden_state = output.last_hidden_state # N, C_o, 768
            text_features = last_hidden_state.mean(dim=1).squeeze() # N, 768
            all_text_features.append(text_features)
        all_text_features = jt.stack(tuple(all_text_features),dim=0).cuda()#C, N, 512
        print(f"Prompt ensembling (n={num_temp}, size={all_text_features.size()})")
        del model
        del tokenizer
    else:
        assert False
    
    return all_text_features
