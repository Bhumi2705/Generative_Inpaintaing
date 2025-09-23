import streamlit as st
from src.inpaint import load_model, run_inpainting
from src.utils import load_image, save_output
from src.caption import generate_caption
from src.depth import generate_depth_map
from PIL import Image
import io, base64
import streamlit.components.v1 as components

st.set_page_config(page_title="AI Inpainting + 3D + Caption", layout="wide")
st.title("🖌️ AI Smart Inpainting Tool — with Depth 3D Viewer & Caption")

tabs = st.tabs(["Inpainting", "3D Depth Viewer + Caption", "About"])

# --- Inpainting ---
with tabs[0]:
    st.header("Inpainting")
    img_file = st.file_uploader("Upload Image", type=["jpg","png","jpeg"])
    mask_file = st.file_uploader("Upload Mask", type=["png","jpg","jpeg"])
    prompt = st.text_input("Prompt", "Fill with natural sky and clouds")
    neg_prompt = st.text_input("Negative Prompt", "no watermark, no text")
    style = st.selectbox("Style", ["realistic","cartoon","anime","sketch"])

    if img_file and mask_file and st.button("Run Inpainting"):
        image = load_image(img_file)
        mask = load_image(mask_file)
        st.image([image, mask], caption=["Original","Mask"], width=300)

        with st.spinner("Generating..."):
            pipe = load_model()
            result = run_inpainting(pipe, image, mask, prompt, neg_prompt, style)
            path = save_output(result)

        st.success("Done ✅")
        st.image(result, caption="Restored", use_column_width=True)
        st.download_button("Download Result", open(path,"rb"), file_name="result.png")

# --- 3D Depth Viewer + Caption ---
with tabs[1]:
    st.header("3D Depth Viewer + Caption")
    up_img = st.file_uploader("Upload Image for 3D + Caption", type=["jpg","png","jpeg"], key="view_img")

    if up_img:
        pil_img = load_image(up_img)
        st.image(pil_img, caption="Uploaded", width=300)

        if st.button("Generate Caption"):
            with st.spinner("AI describing image..."):
                caption = generate_caption(pil_img)
            st.success("Caption ✅")
            st.markdown(f"**{caption}**")

        # Generate depth map
        with st.spinner("Generating depth map..."):
            depth_img = generate_depth_map(pil_img)
        st.image(depth_img, caption="Depth Map", width=300)

        # Convert both to base64
        buf_img, buf_depth = io.BytesIO(), io.BytesIO()
        pil_img.save(buf_img, format="PNG")
        depth_img.save(buf_depth, format="PNG")
        img_b64 = base64.b64encode(buf_img.getvalue()).decode()
        depth_b64 = base64.b64encode(buf_depth.getvalue()).decode()

        # ✅ Fix: Escape curly braces for JS inside f-string
        html = f"""
        <!DOCTYPE html>
        <html>
        <head><meta charset="utf-8"><style>body{{margin:0}}</style></head>
        <body>
        <script src="https://unpkg.com/three@0.152.2/build/three.min.js"></script>
        <script src="https://unpkg.com/three@0.152.2/examples/js/controls/OrbitControls.js"></script>
        <div id="c"></div>
        <script>
        const scene=new THREE.Scene();
        const camera=new THREE.PerspectiveCamera(60,window.innerWidth/500,0.1,1000);
        camera.position.set(0,0,2.5);
        const renderer=new THREE.WebGLRenderer();renderer.setSize(window.innerWidth,500);
        document.body.appendChild(renderer.domElement);

        const loader=new THREE.TextureLoader();
        const tex=loader.load("data:image/png;base64,{img_b64}");

        const geo=new THREE.PlaneGeometry(2,2,200,200);
        const mat=new THREE.MeshBasicMaterial({{map:tex, side:THREE.DoubleSide}});
        const plane=new THREE.Mesh(geo,mat);
        scene.add(plane);

        // displace vertices using depth
        const img=new Image();
        img.src="data:image/png;base64,{depth_b64}";
        img.onload=()=>{{
            const canvas=document.createElement('canvas');
            const ctx=canvas.getContext('2d');
            canvas.width=img.width;canvas.height=img.height;
            ctx.drawImage(img,0,0);
            const data=ctx.getImageData(0,0,img.width,img.height).data;
            const pos=plane.geometry.attributes.position;
            for(let i=0;i<pos.count;i++){{   // ✅ double braces
                const x=i%200,y=Math.floor(i/200);
                const idx=(y*img.width+x)*4;
                const d=data[idx]/255.0;
                pos.setZ(i,d*0.5);
            }}
            pos.needsUpdate=true;
        }}

        const controls=new THREE.OrbitControls(camera,renderer.domElement);
        function animate(){{requestAnimationFrame(animate);controls.update();renderer.render(scene,camera);}}
        animate();
        </script></body></html>
        """
        components.html(html, height=520)

# --- About ---
with tabs[2]:
    st.write("This project combines Stable Diffusion inpainting, BLIP captioning, and Depth-based 3D interactive viewer.")
