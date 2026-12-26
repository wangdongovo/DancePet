import Accelerate
import SwiftUI
import AVFoundation
import CoreML
import CoreImage
import UniformTypeIdentifiers
import Vision

struct Failure: LocalizedError {
    let message: String
    init(_ message: String) { self.message = message }
    var errorDescription: String? { message }
}

func buffer(_ w:Int,_ h:Int) throws -> CVPixelBuffer {
    var b: CVPixelBuffer?
    guard CVPixelBufferCreate(nil,w,h,kCVPixelFormatType_32BGRA,
        nil,&b) == 0, let b else { throw Failure("无法创建画面缓冲区") }
    return b
}

func draw(_ raw:CVPixelBuffer,_ dst:CVPixelBuffer,_ rect:CGRect,_ transform:CGAffineTransform) throws {
    guard CVPixelBufferLockBaseAddress(raw,.readOnly)==0 else {throw Failure("无法读取画面")}
    defer { CVPixelBufferUnlockBaseAddress(raw,.readOnly) }
    guard CVPixelBufferLockBaseAddress(dst,[])==0 else {throw Failure("无法写入画面")}
    defer { CVPixelBufferUnlockBaseAddress(dst,[]) }
    let rgb = CGColorSpaceCreateDeviceRGB()
    func context(_ b:CVPixelBuffer) -> CGContext? {
        CGContext(data:CVPixelBufferGetBaseAddress(b),width:CVPixelBufferGetWidth(b),height:CVPixelBufferGetHeight(b),bitsPerComponent:8,bytesPerRow:CVPixelBufferGetBytesPerRow(b),space:rgb,bitmapInfo:CGBitmapInfo.byteOrder32Little.rawValue | CGImageAlphaInfo.noneSkipFirst.rawValue)
    }
    guard let image = context(raw)?.makeImage(),let ctx = context(dst) else {throw Failure("无法转换画面")}
    ctx.setFillColor(gray:0,alpha:1)
    ctx.fill(CGRect(x:0,y:0,width:1280,height:720))
    let source = CGRect(x:0,y:0,width:image.width,height:image.height)
    let rotated = source.applying(transform)
    ctx.translateBy(x:rect.midX,y:rect.midY)
    ctx.scaleBy(x:rect.width/rotated.width,y:rect.height/rotated.height)
    ctx.translateBy(x:-rotated.midX,y:-rotated.midY)
    ctx.concatenate(transform)
    ctx.interpolationQuality = .high
    ctx.draw(image,in:source)
    ctx.flush()
}
// Read each plane with its own stride. Output is premultiplied BGRA.
@_silgen_name("dpCreate") func dpCreate(_ path:UnsafePointer<CChar>,_ pts:UnsafePointer<Float>?,_ n:Int32,_ error:UnsafeMutablePointer<CChar>)->UnsafeMutableRawPointer?
@_silgen_name("dpRun") func dpRun(_ ptr:UnsafeMutableRawPointer,_ p:UnsafeMutablePointer<UInt8>,_ w:Int32,_ h:Int32,_ stride:Int32,_ a:UnsafeMutablePointer<UInt8>,_ error:UnsafeMutablePointer<CChar>)->Int32
@_silgen_name("dpFree") func dpFree(_ ptr:UnsafeMutableRawPointer)
@_silgen_name("cleanMake") func cleanMake()->UnsafeMutableRawPointer
@_silgen_name("cleanFree") func cleanFree(_ p:UnsafeMutableRawPointer)
@_silgen_name("cleanRun") func cleanRun(_ p:UnsafeMutableRawPointer,_ src:UnsafeMutablePointer<UInt8>,_ w:Int32,_ h:Int32,_ stride:Int32,_ alpha:UnsafeMutablePointer<UInt8>)
@_silgen_name("touchUp") func touchUp(_ p:UnsafeMutableRawPointer,_ w:Int32,_ h:Int32,_ alpha:UnsafeMutablePointer<UInt8>)
final class Guidance {
    let cleaner=cleanMake()
    let ptr:UnsafeMutableRawPointer?
    init(_ path:String,_ points:[Float],useSAM:Bool) throws {
        if useSAM {
            var msg=[CChar](repeating:0,count:512)
            guard let p=dpCreate(path,points,Int32(points.count/3),&msg) else {throw Failure(String(cString:msg))}
            ptr=p
        } else {
            ptr=nil
        }
    }
    deinit {
        if let ptr { dpFree(ptr) }
        cleanFree(cleaner)
    }
}

// Extract crisp, halo-free foreground matte using Apple Vision (Neural Engine).
// Returns nil only if Vision detects no foreground instance on this frame.
private func visionAlpha(_ src:CVPixelBuffer,_ dstAlpha:UnsafeMutablePointer<UInt8>,_ w:Int,_ h:Int) -> Bool {
    let handler=VNImageRequestHandler(cvPixelBuffer:src,options:[:])
    let req=VNGenerateForegroundInstanceMaskRequest()
    guard (try? handler.perform([req])) != nil,
          let obs=req.results?.first,
          !obs.allInstances.isEmpty,
          let maskBuf=try? obs.generateScaledMaskForImage(forInstances:obs.allInstances,from:handler) else {
        return false
    }
    guard CVPixelBufferLockBaseAddress(maskBuf,.readOnly)==0 else {return false}
    defer {CVPixelBufferUnlockBaseAddress(maskBuf,.readOnly)}
    let mw=CVPixelBufferGetWidth(maskBuf),mh=CVPixelBufferGetHeight(maskBuf)
    let mStride=CVPixelBufferGetBytesPerRow(maskBuf)
    let fmt=CVPixelBufferGetPixelFormatType(maskBuf)
    guard let mBase=CVPixelBufferGetBaseAddress(maskBuf) else {return false}
    if mw==w && mh==h && fmt==kCVPixelFormatType_OneComponent32Float {
        for y in 0..<h {
            let row=mBase.advanced(by:y*mStride).assumingMemoryBound(to:Float.self)
            let out=dstAlpha+y*w
            for x in 0..<w {
                let v=row[x]
                out[x]=UInt8(v<=0 ? 0 : (v>=1 ? 255 : Int(v*255.0+0.5)))
            }
        }
        return true
    } else if mw==w && mh==h && fmt==kCVPixelFormatType_OneComponent8 {
        for y in 0..<h {
            let row=mBase.advanced(by:y*mStride).assumingMemoryBound(to:UInt8.self)
            memcpy(dstAlpha+y*w,row,w)
        }
        return true
    } else if fmt==kCVPixelFormatType_OneComponent32Float {
        // Bilinear resample if Vision returns a different size
        for y in 0..<h {
            let fy=max(0,min(Float(mh-1),(Float(y)+0.5)*Float(mh)/Float(h)-0.5))
            let y0=min(Int(fy),mh-2),uy=fy-Float(y0)
            let r0=mBase.advanced(by:y0*mStride).assumingMemoryBound(to:Float.self)
            let r1=mBase.advanced(by:(y0+1)*mStride).assumingMemoryBound(to:Float.self)
            let out=dstAlpha+y*w
            for x in 0..<w {
                let fx=max(0,min(Float(mw-1),(Float(x)+0.5)*Float(mw)/Float(w)-0.5))
                let x0=min(Int(fx),mw-2),ux=fx-Float(x0)
                let v0=r0[x0]*(1-ux)+r0[x0+1]*ux
                let v1=r1[x0]*(1-ux)+r1[x0+1]*ux
                let v=v0*(1-uy)+v1*uy
                out[x]=UInt8(v<=0 ? 0 : (v>=1 ? 255 : Int(v*255.0+0.5)))
            }
        }
        return true
    }
    return false
}

func rotateBuffer(_ src:CVPixelBuffer,_ dst:CVPixelBuffer,_ rotateCW:Bool) throws {
    guard CVPixelBufferLockBaseAddress(src,.readOnly)==0 else {throw Failure("无法读取画面")}
    defer { CVPixelBufferUnlockBaseAddress(src,.readOnly) }
    guard CVPixelBufferLockBaseAddress(dst,[])==0 else {throw Failure("无法写入画面")}
    defer { CVPixelBufferUnlockBaseAddress(dst,[]) }
    var s=vImage_Buffer(data:CVPixelBufferGetBaseAddress(src),height:UInt(CVPixelBufferGetHeight(src)),width:UInt(CVPixelBufferGetWidth(src)),rowBytes:CVPixelBufferGetBytesPerRow(src))
    var d=vImage_Buffer(data:CVPixelBufferGetBaseAddress(dst),height:UInt(CVPixelBufferGetHeight(dst)),width:UInt(CVPixelBufferGetWidth(dst)),rowBytes:CVPixelBufferGetBytesPerRow(dst))
    var bg:[UInt8]=[0,0,0,255]
    let rot=rotateCW ? UInt8(kRotate90DegreesClockwise) : UInt8(kRotate270DegreesClockwise)
    guard vImageRotate90_ARGB8888(&s,&d,rot,&bg,vImage_Flags(kvImageNoFlags))==0 else {throw Failure("画面旋转失败")}
}

func scaleInto(_ src:CVPixelBuffer,_ dst:CVPixelBuffer,_ rect:CGRect) throws {
    guard CVPixelBufferLockBaseAddress(src,.readOnly)==0 else {throw Failure("无法读取画面")}
    defer { CVPixelBufferUnlockBaseAddress(src,.readOnly) }
    guard CVPixelBufferLockBaseAddress(dst,[])==0 else {throw Failure("无法写入画面")}
    defer { CVPixelBufferUnlockBaseAddress(dst,[]) }
    let dw=CVPixelBufferGetWidth(dst),dh=CVPixelBufferGetHeight(dst),dStride=CVPixelBufferGetBytesPerRow(dst)
    let base=CVPixelBufferGetBaseAddress(dst)!.assumingMemoryBound(to:UInt8.self)
    if Int(rect.width) != dw || Int(rect.height) != dh {
        for y in 0..<dh { memset(base+y*dStride,0,dw*4) }
    }
    var s=vImage_Buffer(data:CVPixelBufferGetBaseAddress(src),height:UInt(CVPixelBufferGetHeight(src)),width:UInt(CVPixelBufferGetWidth(src)),rowBytes:CVPixelBufferGetBytesPerRow(src))
    let off=Int(rect.minY)*dStride+Int(rect.minX)*4
    var d=vImage_Buffer(data:base+off,height:UInt(rect.height),width:UInt(rect.width),rowBytes:dStride)
    guard vImageScale_ARGB8888(&s,&d,nil,vImage_Flags(kvImageHighQualityResampling))==0 else {throw Failure("画面缩放失败")}
}

func composite(_ src:CVPixelBuffer,_ mask:CVPixelBuffer,_ fg:CVPixelBuffer,_ rect:CGRect,_ rotated:Bool,_ dst:CVPixelBuffer,_ engine:Guidance) throws {
    let w = CVPixelBufferGetWidth(dst), h = CVPixelBufferGetHeight(dst)
    guard CVPixelBufferGetPixelFormatType(mask) == kCVPixelFormatType_OneComponent8,
          CVPixelBufferGetPixelFormatType(fg) == kCVPixelFormatType_32BGRA,
          [mask,fg].allSatisfy({CVPixelBufferGetWidth($0)==1280 && CVPixelBufferGetHeight($0)==720}) else {throw Failure("模型输出格式不兼容")}
    var locked = [CVPixelBuffer]()
    defer { for b in locked { CVPixelBufferUnlockBaseAddress(b,.readOnly) } }
    for b in [src,mask,fg] {
        guard CVPixelBufferLockBaseAddress(b,.readOnly)==0 else {throw Failure("无法读取画面")}
        locked.append(b)
    }
    guard CVPixelBufferLockBaseAddress(dst,[])==0 else {throw Failure("无法写入透明画面")}
    defer { CVPixelBufferUnlockBaseAddress(dst,[]) }
    func crop(_ b:CVPixelBuffer,_ channels:Int)->vImage_Buffer {
        let stride = CVPixelBufferGetBytesPerRow(b)
        let offset = Int(rect.minY)*stride + Int(rect.minX)*channels
        return vImage_Buffer(data:CVPixelBufferGetBaseAddress(b)!+offset,height:UInt(rect.height),width:UInt(rect.width),rowBytes:stride)
    }
    var m = crop(mask,1), f = crop(fg,4)
    let alpha = UnsafeMutablePointer<UInt8>.allocate(capacity:w*h)
    defer { alpha.deallocate() }
    var a = vImage_Buffer(data:alpha,height:UInt(h),width:UInt(w),rowBytes:w)
    let dstStride = CVPixelBufferGetBytesPerRow(dst)
    var color = vImage_Buffer(data:CVPixelBufferGetBaseAddress(dst),height:UInt(h),width:UInt(w),rowBytes:dstStride)
    if rotated {
        let rw=Int(rect.height),rh=Int(rect.width)
        let rMask=UnsafeMutablePointer<UInt8>.allocate(capacity:rw*rh)
        let rFg=UnsafeMutablePointer<UInt8>.allocate(capacity:rw*rh*4)
        defer { rMask.deallocate(); rFg.deallocate() }
        var rm=vImage_Buffer(data:rMask,height:UInt(rh),width:UInt(rw),rowBytes:rw)
        var rf=vImage_Buffer(data:rFg,height:UInt(rh),width:UInt(rw),rowBytes:rw*4)
        let bg1:UInt8=0
        var bg4:[UInt8]=[0,0,0,255]
        let rot=UInt8(kRotate270DegreesClockwise)
        guard vImageRotate90_Planar8(&m,&rm,rot,bg1,vImage_Flags(kvImageNoFlags))==0,
              vImageRotate90_ARGB8888(&f,&rf,rot,&bg4,vImage_Flags(kvImageNoFlags))==0,
              vImageScale_Planar8(&rm,&a,nil,vImage_Flags(kvImageHighQualityResampling))==0,
              vImageScale_ARGB8888(&rf,&color,nil,vImage_Flags(kvImageHighQualityResampling))==0 else {throw Failure("蒙版旋转缩放失败")}
    } else {
        guard vImageScale_Planar8(&m,&a,nil,vImage_Flags(kvImageHighQualityResampling))==0,
              vImageScale_ARGB8888(&f,&color,nil,vImage_Flags(kvImageHighQualityResampling))==0 else {throw Failure("蒙版缩放失败")}
    }
    // Bound the influence of independent Vision predictions. Never switch
    // the entire silhouette on a missed detection.
    let vision = UnsafeMutablePointer<UInt8>.allocate(capacity:w*h)
    defer {vision.deallocate()}
    if visionAlpha(src,vision,w,h) {
        for i in 0..<w*h {
            let base=Int(alpha[i])
            let delta=Int(vision[i])-base
            alpha[i]=UInt8(clamping:base+max(-20,min(36,delta/4)))
        }
    }
    let srcStride = CVPixelBufferGetBytesPerRow(src)
    let source = CVPixelBufferGetBaseAddress(src)!.assumingMemoryBound(to:UInt8.self)
    let target = color.data.assumingMemoryBound(to:UInt8.self)
    // 2. When user supplied correction strokes, run SAM 2.1 + MaGGIe guidance.
    if let ptr = engine.ptr {
        var msg=[CChar](repeating:0,count:512)
        guard dpRun(ptr,source,Int32(w),Int32(h),Int32(srcStride),alpha,&msg)==1 else { throw Failure(String(cString:msg)) }

    }
    // 3. Full-resolution Fast RGB Guided Filter + isolated speck cleanup + single mild temporal EMA.
    cleanRun(engine.cleaner,source,Int32(w),Int32(h),Int32(srcStride),alpha)
    // 4. Enforce user-placed positive/negative strokes if any.
    if let ptr = engine.ptr { touchUp(ptr,Int32(w),Int32(h),alpha) }
    // 4. Clean foreground color estimation & premultiplied output:
    //    - Solid interior keeps full-res original RGB untouched.
    //    - Semi-transparent edge band uses high-res RVM foreground estimate blended smoothly
    //      with a soft interior color pull to suppress background color spill (halos).
    for row in 0..<h {
        let b=source+row*srcStride
        let d=target+row*dstStride
        for i in 0..<w {
            let j=row*w+i,k=4*i
            let opacity=Int(alpha[j])
            if opacity==0 {
                d[k]=0;d[k+1]=0;d[k+2]=0;d[k+3]=0
                continue
            }
            if opacity>=248 {
                d[k]=b[k];d[k+1]=b[k+1];d[k+2]=b[k+2];d[k+3]=UInt8(opacity)
                continue
            }
            // Soft blend: original pixel inside, RVM foreground estimate near transparent edges.
            let t=Float(opacity)/255.0
            var mixFg=clamp01((0.92-t)/0.55)
            // For very translucent fringe pixels, blend toward the closest confident foreground pixel
            // to eliminate colored wall/curtain spill on white hair, antlers, or lace.
            var pullB=Float(d[k]),pullG=Float(d[k+1]),pullR=Float(d[k+2])
            if opacity<170 && i>0 && i<w-1 && row>0 && row<h-1 {
                var wSum:Float=0,sb:Float=0,sg:Float=0,sr:Float=0
                let rad=3
                let y0=max(0,row-rad),y1=min(h-1,row+rad)
                let x0=max(0,i-rad),x1=min(w-1,i+rad)
                for yy in y0...y1 {
                    let aRow=yy*w
                    let pRow=source+yy*srcStride
                    for xx in x0...x1 {
                        let na=Int(alpha[aRow+xx])
                        if na>215 {
                            let ww=Float(na-200)
                            sb+=Float(pRow[xx*4])*ww
                            sg+=Float(pRow[xx*4+1])*ww
                            sr+=Float(pRow[xx*4+2])*ww
                            wSum+=ww
                        }
                    }
                }
                if wSum>0 {
                    let ib=sb/wSum,ig=sg/wSum,ir=sr/wSum
                    let spill=min(0.65,clamp01((170.0-Float(opacity))/130.0))
                    pullB=pullB*(1.0-spill)+ib*spill
                    pullG=pullG*(1.0-spill)+ig*spill
                    pullR=pullR*(1.0-spill)+ir*spill
                    mixFg=max(mixFg,spill)
                }
            }
            let ob=Float(b[k])*(1.0-mixFg)+pullB*mixFg
            let og=Float(b[k+1])*(1.0-mixFg)+pullG*mixFg
            let or_=Float(b[k+2])*(1.0-mixFg)+pullR*mixFg
            d[k]=UInt8(min(255,max(0,Int((ob*t)+0.5))))
            d[k+1]=UInt8(min(255,max(0,Int((og*t)+0.5))))
            d[k+2]=UInt8(min(255,max(0,Int((or_*t)+0.5))))
            d[k+3]=UInt8(opacity)
        }
    }
}

@inline(__always) private func clamp01(_ x:Float)->Float { x<0 ? 0 : (x>1 ? 1 : x) }

func blackFrame(_ raw:CVPixelBuffer)->Bool {
    guard CVPixelBufferLockBaseAddress(raw,.readOnly)==0 else {return false}
    defer { CVPixelBufferUnlockBaseAddress(raw,.readOnly) }
    guard let data = CVPixelBufferGetBaseAddress(raw)?.assumingMemoryBound(to:UInt8.self) else {return false}
    for y in stride(from:0,to:CVPixelBufferGetHeight(raw),by:24) {
        for x in stride(from:0,to:CVPixelBufferGetWidth(raw),by:24) {
            let i = y*CVPixelBufferGetBytesPerRow(raw)+4*x
            if max(data[i],data[i+1],data[i+2])>8 {return false}
        }
    }
    return true
}

@_silgen_name("autodpCreate") func autodpCreate(_ path:UnsafePointer<CChar>,_ pts:UnsafePointer<Float>?,_ n:Int32,_ error:UnsafeMutablePointer<CChar>)->UnsafeMutableRawPointer?
@_silgen_name("autodpRun") func autodpRun(_ ptr:UnsafeMutableRawPointer,_ p:UnsafeMutablePointer<UInt8>,_ w:Int32,_ h:Int32,_ stride:Int32,_ a:UnsafeMutablePointer<UInt8>,_ error:UnsafeMutablePointer<CChar>)->Int32
@_silgen_name("autodpFree") func autodpFree(_ ptr:UnsafeMutableRawPointer)
@_silgen_name("autocleanMake") func autocleanMake()->UnsafeMutableRawPointer
@_silgen_name("autocleanFree") func autocleanFree(_ p:UnsafeMutableRawPointer)
@_silgen_name("autocleanRun") func autocleanRun(_ p:UnsafeMutableRawPointer,_ src:UnsafeMutablePointer<UInt8>,_ w:Int32,_ h:Int32,_ stride:Int32,_ alpha:UnsafeMutablePointer<UInt8>)
@_silgen_name("autotouchUp") func autotouchUp(_ p:UnsafeMutableRawPointer,_ w:Int32,_ h:Int32,_ alpha:UnsafeMutablePointer<UInt8>)
final class autoGuidance {
    let cleaner=autocleanMake()
    let ptr:UnsafeMutableRawPointer
    init(_ path:String,_ points:[Float]) throws {
        var msg=[CChar](repeating:0,count:512)
        guard let p=autodpCreate(path,points,Int32(points.count/3),&msg) else {throw Failure(String(cString:msg))}
        ptr=p
    }
    deinit {autodpFree(ptr);autocleanFree(cleaner)}
}

func autocomposite(_ src:CVPixelBuffer,_ mask:CVPixelBuffer,_ fg:CVPixelBuffer,_ rect:CGRect,_ dst:CVPixelBuffer,_ history:inout [UInt32],_ engine:autoGuidance) throws {
    let w = CVPixelBufferGetWidth(dst), h = CVPixelBufferGetHeight(dst)
    guard CVPixelBufferGetPixelFormatType(mask) == kCVPixelFormatType_OneComponent8,
          CVPixelBufferGetPixelFormatType(fg) == kCVPixelFormatType_32BGRA,
          [mask,fg].allSatisfy({CVPixelBufferGetWidth($0)==1280 && CVPixelBufferGetHeight($0)==720}) else {throw Failure("模型输出格式不兼容")}
    var locked = [CVPixelBuffer]()
    defer { for b in locked { CVPixelBufferUnlockBaseAddress(b,.readOnly) } }
    for b in [src,mask,fg] {
        guard CVPixelBufferLockBaseAddress(b,.readOnly)==0 else {throw Failure("无法读取画面")}
        locked.append(b)
    }
    guard CVPixelBufferLockBaseAddress(dst,[])==0 else {throw Failure("无法写入透明画面")}
    defer { CVPixelBufferUnlockBaseAddress(dst,[]) }
    func crop(_ b:CVPixelBuffer,_ channels:Int)->vImage_Buffer {
        let stride = CVPixelBufferGetBytesPerRow(b)
        let offset = Int(rect.minY)*stride + Int(rect.minX)*channels
        return vImage_Buffer(data:CVPixelBufferGetBaseAddress(b)!+offset,height:UInt(rect.height),width:UInt(rect.width),rowBytes:stride)
    }
    var m = crop(mask,1), f = crop(fg,4)
    let alpha = UnsafeMutablePointer<UInt8>.allocate(capacity:w*h)
    defer { alpha.deallocate() }
    var a = vImage_Buffer(data:alpha,height:UInt(h),width:UInt(w),rowBytes:w)
    var color = vImage_Buffer(data:CVPixelBufferGetBaseAddress(dst),height:UInt(h),width:UInt(w),rowBytes:CVPixelBufferGetBytesPerRow(dst))
    guard vImageScale_Planar8(&m,&a,nil,0)==0, vImageScale_ARGB8888(&f,&color,nil,0)==0 else {throw Failure("蒙版缩放失败")}
    let warm = history.count == w*h
    if !warm {history = [UInt32](repeating:0,count:w*h)}
    let source = CVPixelBufferGetBaseAddress(src)!.assumingMemoryBound(to:UInt8.self)
    let target = color.data.assumingMemoryBound(to:UInt8.self)
    var msg=[CChar](repeating:0,count:512)
    guard autodpRun(engine.ptr,source,Int32(w),Int32(h),Int32(CVPixelBufferGetBytesPerRow(src)),alpha,&msg)==1 else { throw Failure(String(cString:msg)) }
    let contour=UnsafeMutablePointer<UInt8>.allocate(capacity:w*h)
    defer {contour.deallocate()}
    for row in 0..<h {
        let b = source + row*CVPixelBufferGetBytesPerRow(src)
        let d = target + row*color.rowBytes
        for i in 0..<w {
            let k = i*4, j = row*w+i
            var v = Int(alpha[j])
            // Use history only where local color remains stable.
            let last = history[j]
            if warm {
                let delta = max(abs(Int(b[k])-Int(last&255)),abs(Int(b[k+1])-Int((last>>8)&255)),abs(Int(b[k+2])-Int((last>>16)&255)))
                let weight = max(0,204-delta*5)
                v = (v*(256-weight)+Int(last>>24)*weight+128)>>8
            }
            history[j] = UInt32(b[k]) | (UInt32(b[k+1])<<8) | (UInt32(b[k+2])<<16) | (UInt32(v)<<24)
            // Suppress faint background and pull soft outlines slightly inward.
            if v > 42 && v < 242 && row>0 && row<h-1 && i>0 && i<w-1 {
                let low = min(alpha[j-1],alpha[j+1],alpha[j-w],alpha[j+w])
                v -= max(0,v-Int(low))/4
            }
            // Reject uncertain fringe whose observed color differs from the
            // estimated foreground. Bound the correction for fast movement.
            let spill = max(abs(Int(b[k])-Int(d[k])),abs(Int(b[k+1])-Int(d[k+1])),abs(Int(b[k+2])-Int(d[k+2])))
            let threshold = 155 + min(39,max(0,spill-15)/2)
            contour[j] = v >= threshold ? 255 : 0
        }
    }
    alpha.update(from:contour,count:w*h)
    // Adapt the opening and closing radii to the source resolution.
    let scratch = UnsafeMutablePointer<UInt8>.allocate(capacity:w*h)
    defer {scratch.deallocate()}
    var tmp = vImage_Buffer(data:scratch,height:UInt(h),width:UInt(w),rowBytes:w)
    let open = UInt(max(1,min(w,h)/140)*2+1)
    let close = UInt(max(1,min(w,h)/200)*2+1)
    guard vImageMin_Planar8(&a,&tmp,nil,0,0,open,open,0)==0,
          vImageMax_Planar8(&tmp,&a,nil,0,0,open,open,0)==0,
          vImageMax_Planar8(&a,&tmp,nil,0,0,close,close,0)==0,
          vImageMin_Planar8(&tmp,&a,nil,0,0,close+2,close+2,0)==0 else {throw Failure("轮廓处理失败")}
    // Flood fill on a padded mask: keep one subject and fill enclosed pinholes.
    let stride=w+2
    var grid=[UInt8](repeating:3,count:stride*(h+2))
    for y in 0..<h {
        for x in 0..<w {
            grid[(y+1)*stride+x+1] = min(x,y,w-1-x,h-1-y)<2 ? 0 : alpha[y*w+x]/255
        }
    }
    let offsets=[-1,1,-stride,stride]
    var queue=[Int32](),best=[Int32]()
    var holes=[[Int32]]()
    for j in grid.indices where grid[j]<2 {
        let kind=grid[j]
        grid[j]=2
        queue.removeAll(keepingCapacity:true)
        queue.append(Int32(j))
        var head=0
        while head<queue.count {
            let pos=Int(queue[head])
            head+=1
            for delta in offsets where grid[pos+delta]==kind {
                grid[pos+delta]=2
                queue.append(Int32(pos+delta))
            }
        }
        if kind==1 && head>best.count {swap(&queue,&best)}
        if kind==0 && head<w*h/400 && j != stride+1 {
            holes.append(queue)
        }
    }
    for p in best {grid[Int(p)]=5}
    for hole in holes {
        if hole.contains(where:{p in offsets.contains(where:{grid[Int(p)+$0]==5})}) {
            for p in hole {grid[Int(p)]=4}
        }
    }
    for y in 0..<h {
        let base=(y+1)*stride+1
        for x in 0..<w {
            let j=base+x
            alpha[y*w+x]=grid[j]>=4 ? 255:0
        }
    }
    guard vImageBoxConvolve_Planar8(&a,&tmp,nil,0,0,3,3,0,vImage_Flags(kvImageEdgeExtend))==0 else {throw Failure("边缘处理失败")}
    for i in 0..<w*h {alpha[i]=min(alpha[i],scratch[i])}
    autocleanRun(engine.cleaner,source,Int32(w),Int32(h),Int32(CVPixelBufferGetBytesPerRow(src)),alpha)
    autotouchUp(engine.ptr,Int32(w),Int32(h),alpha)
    for row in 0..<h {
        let b=source+row*CVPixelBufferGetBytesPerRow(src)
        let d=target+row*color.rowBytes
        for i in 0..<w {
            let j=row*w+i,k=4*i
            let opacity=Int(alpha[j])
            // Use RVM's foreground estimate near edges and original pixels inside.
            let mix = min(255,(255-opacity)*2)
            for c in 0..<3 {
                let pixel = (Int(b[k+c])*(255-mix)+Int(d[k+c])*mix+127)/255
                d[k+c] = UInt8((pixel*opacity+127)/255)
            }
            d[k+3] = UInt8(opacity)
        }
    }
}


func process(_ url:URL, points:[Float], progress:@escaping (Double)->Void) async throws -> URL {
    let asset = AVURLAsset(url:url)
    guard let track = try await asset.loadTracks(withMediaType:.video).first else { throw Failure("没有可读取的视频轨道") }
    let orientation = try await track.load(.preferredTransform)
    let flip = CGAffineTransform(scaleX:1,y:-1)
    let transform = flip.concatenating(orientation).concatenating(flip)
    let size = try await track.load(.naturalSize).applying(transform)
    let duration = try await asset.load(.duration).seconds
    guard duration.isFinite, duration > 0, size.width != 0, size.height != 0 else { throw Failure("视频尺寸或时长无效") }
    let scale = min(1280/abs(size.width),720/abs(size.height))
    let mw = max(2,Int(abs(size.width)*scale/2)*2), mh = max(2,Int(abs(size.height)*scale/2)*2)
    let rect = CGRect(x:(1280-mw)/2,y:(720-mh)/2,width:mw,height:mh)
    let isPortrait = false
    let outputScale = min(1,1440/max(abs(size.width),abs(size.height)),810/min(abs(size.width),abs(size.height)))
    let w = max(2,Int(abs(size.width)*outputScale/2)*2)
    let h = max(2,Int(abs(size.height)*outputScale/2)*2)
    guard let file = Bundle.main.url(forResource:"RVM",withExtension:"mlmodel") else { throw Failure("缺少 RVM 模型") }
    let compiled = try await MLModel.compileModel(at:file)
    defer { try? FileManager.default.removeItem(at:compiled) }
    let config = MLModelConfiguration()
    config.computeUnits = points.isEmpty ? .cpuOnly : .all
    let model = try MLModel(contentsOf:compiled,configuration:config)
    let reader = try AVAssetReader(asset:asset)
    let output = AVAssetReaderTrackOutput(track:track,outputSettings:[kCVPixelBufferPixelFormatTypeKey as String:kCVPixelFormatType_32BGRA])
    reader.add(output)
    let dir = URL.applicationSupportDirectory.appending(path:"DancePet")
    try FileManager.default.createDirectory(at:dir,withIntermediateDirectories:true)
    let dest = dir.appending(path:UUID().uuidString+".mov")
    let matteURL=dest.deletingPathExtension().appendingPathExtension("mask")
    let store=try MatteWriter(matteURL,w,h)
    var committed=false
    defer { if !committed {try? FileManager.default.removeItem(at:matteURL)} }
    let writer = try AVAssetWriter(outputURL:dest,fileType:.mov)
    defer {
        if writer.status != .completed {
            if writer.status == .writing { writer.cancelWriting() }
            try? FileManager.default.removeItem(at:dest)
        }
    }
    let input = AVAssetWriterInput(mediaType:.video,outputSettings:[AVVideoCodecKey:AVVideoCodecType.hevcWithAlpha,AVVideoWidthKey:w,AVVideoHeightKey:h,AVVideoCompressionPropertiesKey:[AVVideoAverageBitRateKey:max(3500000,w*h*8)]])
    let adapter = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput:input,sourcePixelBufferAttributes:nil)
    writer.add(input)
    guard reader.startReading(),writer.startWriting() else { throw writer.error ?? reader.error ?? Failure("无法启动编解码") }
    let path=Bundle.main.resourceURL!.appending(path:"models").path
    let automatic = points.isEmpty ? try autoGuidance(path,[]) : nil
    let engine = points.isEmpty ? nil : try Guidance(path,points,useSAM:true)
    var history=[UInt32]()
    var features = [String:MLFeatureValue]()
    var start: CMTime?
    while let sample = output.copyNextSampleBuffer() {
        try Task.checkCancellation()
        while !input.isReadyForMoreMediaData {
            guard writer.status == .writing else { throw writer.error ?? Failure("编码中断") }
            try await Task.sleep(nanoseconds:3_000_000)
        }
        try autoreleasepool {
            guard let raw = sample.imageBuffer else { throw Failure("无法解码视频帧") }
            let time = sample.presentationTimeStamp
            if (start == nil || time.seconds > duration-0.20) && blackFrame(raw) { return }
            if start == nil { start = time; writer.startSession(atSourceTime:time) }
            let detail = try buffer(w,h)
            try draw(raw,detail,CGRect(x:0,y:0,width:w,height:h),transform)
            let src = try buffer(1280,720)
            if automatic != nil {
                try draw(raw,src,rect,transform)
            } else if isPortrait {
                // Rotate portrait video 90° CW into RVM's 1280x720 landscape canvas
                // for ~3.1x higher effective dancer pixel resolution.
                let rotated = try buffer(h,w)
                try rotateBuffer(detail,rotated,true)
                try scaleInto(rotated,src,rect)
            } else {
                try scaleInto(detail,src,rect)
            }
            features["src"] = MLFeatureValue(pixelBuffer:src)
            let result = try model.prediction(from:MLDictionaryFeatureProvider(dictionary:features))
            for i in 1...4 { features["r\(i)i"] = result.featureValue(for:"r\(i)o") }
            guard let fg = result.featureValue(for:"fgr")?.imageBufferValue, let mask = result.featureValue(for:"pha")?.imageBufferValue else { throw Failure("缺少人物蒙版") }
            let dst = try buffer(w,h)
            if let automatic {
                try autocomposite(detail,mask,fg,rect,dst,&history,automatic)
            } else if let engine {
                try composite(detail,mask,fg,rect,isPortrait,dst,engine)
            }
            try store.append(dst,(time-(start ?? time)).seconds)
            guard adapter.append(dst,withPresentationTime:time) else { throw writer.error ?? Failure("写入失败") }
            progress(min(0.99,time.seconds/duration))
        }
    }
    guard reader.status == .completed, start != nil else { throw reader.error ?? Failure("没有有效视频帧") }
    input.markAsFinished()
    await writer.finishWriting()
    guard writer.status == .completed else { throw writer.error ?? Failure("视频保存失败") }
    try store.file.close()
    committed=true
    return dest
}

final class DragView:NSView {
    override func mouseDown(with event:NSEvent) { window?.performDrag(with:event) }
}

@MainActor final class Studio:ObservableObject {
    @Published var progress:Double?
    @Published var status = "拖入视频，自动去除背景"
    @Published var size = 330.0 { didSet { resize() } }
    @Published var through = false { didSet { panel.ignoresMouseEvents = through } }
    @Published var problem:String?
    @Published var hover = false
    @Published var playing = false
    @Published var visible = false
    @Published var movie:URL?
    @Published var clips:[URL] = []
    func refresh() {
        let dir = URL.applicationSupportDirectory.appending(path:"DancePet")
        let list = (try? FileManager.default.contentsOfDirectory(at:dir,includingPropertiesForKeys:[.contentModificationDateKey])) ?? []
        clips = list.filter{$0.pathExtension.lowercased()=="mov"}.sorted{date($0)>date($1)}
    }
    func date(_ u:URL)->Date { (try? u.resourceValues(forKeys:[.contentModificationDateKey]).contentModificationDate) ?? .distantPast }
    func title(_ u:URL)->String {
        if u.lastPathComponent == "99bee197-194.mov" {return "99bee197 · 联合精修"}
        if u.lastPathComponent == "99bee197-192.mov" {return "99bee197 · 防闪渐隐"}
        if u.lastPathComponent == "99bee197-19.mov" {return "99bee197 · 发丝优化 1.9"}
        if u.lastPathComponent == "99bee197-17.mov" {return "99bee197 · 联合抠像"}
        if u.lastPathComponent == "99bee197-alpha.mov" {return "99bee197 · 透明直绘"}
        if u.lastPathComponent == "99bee197-clear.mov" {return "99bee197 · 透明版"}
        let name = UserDefaults.standard.string(forKey:u.lastPathComponent) ?? (u.lastPathComponent.hasPrefix("99bee197-") ? "99bee197 · 稳定版" : "视频 " + String(u.lastPathComponent.prefix(4)))
        return name + " · " + date(u).formatted(date:.numeric,time:.shortened)
    }
    func select(_ u:URL) {
        guard task == nil else { return }
        task = Task {
            defer {task = nil}
            do {try await play(u)} catch {problem = error.localizedDescription}
        }
    }
    var task:Task<Void,Never>?
    let panel = NSPanel(contentRect:.zero,styleMask:[.borderless,.nonactivatingPanel],backing:.buffered,defer:false)
    let player = AVQueuePlayer()
    let surface=CALayer()
    var masks:MatteStream?
    var videoOutput:AVPlayerItemVideoOutput?
    weak var attached:AVPlayerItem?
    var display:CADisplayLink?
    @objc func tick(_ link:CADisplayLink) {
        guard visible,let item=player.currentItem else {return}
        if item !== attached {
            let output=AVPlayerItemVideoOutput(pixelBufferAttributes:[kCVPixelBufferPixelFormatTypeKey as String:kCVPixelFormatType_32BGRA])
            output.suppressesPlayerRendering=true
            if let old=attached,let oldOutput=videoOutput {old.remove(oldOutput)}
            item.add(output)
            attached=item
            videoOutput=output
        }
        guard let output=videoOutput else {return}
        let time=output.itemTime(forHostTime:link.targetTimestamp)
        var pts=CMTime.invalid
        guard time.isNumeric,output.hasNewPixelBuffer(forItemTime:time),
              let buf=output.copyPixelBuffer(forItemTime:time,itemTimeForDisplay:&pts),
              let image=transparentFrame(buf,masks,pts.isNumeric ? pts.seconds:time.seconds) else {return}
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        surface.contents=image
        CATransaction.commit()
    }
    var loop:AVPlayerLooper?
    init() {
        panel.isOpaque = false
        panel.backgroundColor = .clear
        panel.hasShadow = false
        panel.level = .floating
        panel.hidesOnDeactivate = false
        panel.collectionBehavior = [.canJoinAllSpaces,.canJoinAllApplications,.fullScreenAuxiliary]
        let view = DragView()
        let layer = surface
        layer.contentsGravity = .resizeAspect
        layer.isOpaque = false
        layer.backgroundColor = NSColor.clear.cgColor
        view.layer = layer
        view.wantsLayer = true
        panel.contentView = view
        display = view.displayLink(target:self,selector:#selector(tick(_:)))
        display?.add(to:.main,forMode:.common)
        player.isMuted = true
        player.automaticallyWaitsToMinimizeStalling = true
        resize()
        if let r = NSScreen.main?.visibleFrame { panel.setFrameOrigin(.init(x:r.maxX-size-24,y:r.minY+12)) }
    }
    var aspect = 1.0
    func resize() {
        panel.setContentSize(.init(width:size*aspect,height:size))
        if let r = panel.screen?.visibleFrame {
            panel.setFrameOrigin(.init(x:max(r.minX,min(panel.frame.minX,r.maxX-size*aspect)),y:max(r.minY,min(panel.frame.minY,r.maxY-size))))
        }
    }
    func play(_ out:URL) async throws {
                if let track = try await AVURLAsset(url:out).loadTracks(withMediaType:.video).first {
                    problem = nil
                    let dims = try await track.load(.naturalSize)
                    aspect = dims.width / dims.height
                    resize()
                } else {throw Failure("无法播放此视频")}
                let path=out.deletingPathExtension().appendingPathExtension("mask")
                masks = FileManager.default.fileExists(atPath:path.path) ? try MatteStream(path):nil
                surface.contents=nil
                loop?.disableLooping()
                player.removeAllItems()
                loop = AVPlayerLooper(player:player,templateItem:AVPlayerItem(url:out))
                movie = out
                panel.orderFrontRegardless()
                visible = true
                player.play()
                playing = true
    }
    func choose() {
        NSApp.activate(ignoringOtherApps:true)
        let dialog = NSOpenPanel()
        dialog.allowedContentTypes = [.movie]
        if dialog.runModal() == .OK, let url = dialog.url { load(url) }
    }
    var correction:NSWindow?
    func correct() {
        guard task == nil else {return}
        NSApp.activate(ignoringOtherApps:true)
        var source:URL?
        if let movie,let path=UserDefaults.standard.string(forKey:"source."+movie.lastPathComponent),FileManager.default.fileExists(atPath:path) {
            source=URL(fileURLWithPath:path)
        }
        if source==nil {
            let dialog=NSOpenPanel()
            dialog.message="选择需要修正的原视频"
            dialog.allowedContentTypes=[.movie]
            if dialog.runModal() == .OK {source=dialog.url}
        }
        guard let source else {return}
        Task {
            do {
                let generator=AVAssetImageGenerator(asset:AVURLAsset(url:source))
                generator.appliesPreferredTrackTransform=true
                generator.maximumSize=CGSize(width:1440,height:1440)
                let image=try await generator.image(at:.zero).image
                let screen=NSScreen.main?.visibleFrame.size ?? CGSize(width:1000,height:760)
                let factor=min(min(860,screen.width-80)/CGFloat(image.width),min(650,screen.height-210)/CGFloat(image.height))
                let dims=CGSize(width:CGFloat(image.width)*factor,height:CGFloat(image.height)*factor)
                let edit=CorrectionState()
                let view=CorrectionView(edit:edit,image:image,dims:dims){[weak self] points in
                    self?.correction?.close()
                    self?.load(source,points:points)
                }
                correction?.close()
                let panel=NSWindow(contentViewController:NSHostingController(rootView:view))
                panel.isReleasedWhenClosed=false
                panel.title="修正首帧 · "+source.lastPathComponent
                panel.styleMask=[.titled,.closable]
                panel.center()
                panel.makeKeyAndOrderFront(nil)
                correction=panel
            } catch {problem=error.localizedDescription}
        }
    }
    func load(_ url:URL,points:[Float]=[]) {
        guard task == nil else { return }
        problem = nil; progress = 0
        status = url.lastPathComponent
        task = Task {
            defer { progress = nil; task = nil }
            do {
                let out = try await process(url,points:points) { pct in
                    DispatchQueue.main.async { if self.progress != nil { self.progress = pct } }
                }
                try Task.checkCancellation()
                UserDefaults.standard.set(url.path,forKey:"source."+out.lastPathComponent)
                UserDefaults.standard.set(url.deletingPathExtension().lastPathComponent+(points.isEmpty ? "":" · 修正"),forKey:out.lastPathComponent)
                refresh()
                try await play(out)
                status = "拖动人物可调整位置"
            } catch { if !Task.isCancelled { problem = error.localizedDescription } }
        }
    }
}

@MainActor final class CorrectionState:ObservableObject {
    @Published var keep=true
    @Published var points=[Float]()
}
struct CorrectionView:View {
    @ObservedObject var edit:CorrectionState
    let image:CGImage
    let dims:CGSize
    let apply:([Float])->Void
    var body:some View {
        VStack(spacing:14) {
            HStack {
                Picker("操作",selection:$edit.keep) {
                    Label("保留",systemImage:"plus.circle").tag(true)
                    Label("移除",systemImage:"minus.circle").tag(false)
                }.pickerStyle(.segmented).labelsHidden().frame(width:180)
                Spacer()
                Button {edit.points.removeLast(3)} label:{Image(systemName:"arrow.uturn.backward")}
                    .disabled(edit.points.isEmpty).help("撤销")
                Button("重置"){edit.points=[]}
            }
            Image(decorative:image,scale:1).resizable()
                .frame(width:dims.width,height:dims.height)
                .overlay {
                    Canvas {ctx,size in
                        for j in stride(from:0,to:edit.points.count,by:3) {
                            let x=CGFloat(edit.points[j])*size.width,y=CGFloat(edit.points[j+1])*size.height
                            let circle=Path(ellipseIn:CGRect(x:x-6,y:y-6,width:12,height:12))
                            ctx.fill(circle,with:.color(edit.points[j+2]>0 ? .green:.red))
                            ctx.stroke(circle,with:.color(.white),lineWidth:1.5)
                        }
                    }.allowsHitTesting(false)
                }
                .contentShape(Rectangle())
                .onTapGesture {p in
                    edit.points += [Float(p.x/dims.width),Float(p.y/dims.height),edit.keep ? 1:0]
                }
            HStack {
                Text("点选衣物、头饰或背景，随后自动跟踪").font(.caption).foregroundStyle(.secondary)
                Spacer()
                Button("生成新版本"){apply(edit.points)}.buttonStyle(.glassProminent).disabled(edit.points.isEmpty)
            }
        }.padding(18).fixedSize()
    }
}

struct StudioView:View {
    @ObservedObject var s:Studio
    func icon(_ symbol:String,_ hint:String,_ action:@escaping ()->Void) -> some View {
        Button(action:action) {
            Image(systemName:symbol).font(.system(size:16,weight:.medium)).frame(width:29,height:31)
        }.buttonStyle(.glass).buttonBorderShape(.circle).help(hint).accessibilityLabel(hint)
    }
    var body:some View {
        VStack(spacing:16) {
            if let p = s.progress {
                HStack(spacing:16) {
                    ZStack {
                        Circle().stroke(.secondary.opacity(0.16),lineWidth:5)
                        Circle().trim(from:0,to:p)
                            .stroke(Color.accentColor.gradient,style:StrokeStyle(lineWidth:5,lineCap:.round))
                            .rotationEffect(.degrees(-90))
                            .animation(.linear(duration:0.18),value:p)
                        Text(p,format:.percent.precision(.fractionLength(0)))
                            .font(.system(size:16,weight:.semibold,design:.rounded)).monospacedDigit()
                    }.frame(width:68,height:68)
                    VStack(alignment:.leading,spacing:6) {
                        Text(p == 0 ? "准备中" : (p >= 0.99 ? "正在保存" : "正在抠像")).font(.headline)
                        Text(s.status).font(.caption).foregroundStyle(.secondary).lineLimit(1).truncationMode(.middle)
                    }.frame(maxWidth:.infinity,alignment:.leading)
                    icon("xmark","取消"){s.task?.cancel()}
                }
            } else if s.movie == nil {
                Button { s.choose() } label:{
                    HStack(spacing:16) {
                        Image(systemName:s.hover ? "arrow.down.circle.fill":"film.stack")
                            .font(.system(size:27,weight:.medium))
                            .foregroundStyle(Color.accentColor)
                            .frame(width:58,height:58)
                            .glassEffect(.regular,in:.circle)
                        Text(s.hover ? "松开导入" : "拖入视频").font(.system(size:17,weight:.semibold))
                        Spacer()
                        Image(systemName:"plus").font(.title3.weight(.medium))
                            .frame(width:34,height:34).glassEffect(.regular.interactive(),in:.circle)
                    }
                    .padding(.horizontal,18).frame(height:100)
                    .background(.primary.opacity(s.hover ? 0.10:0.025),in:RoundedRectangle(cornerRadius:22))
                    .overlay {
                        RoundedRectangle(cornerRadius:22)
                            .strokeBorder(s.hover ? Color.accentColor:Color.primary.opacity(0.22),style:StrokeStyle(lineWidth:1.4,dash:[5,5]))
                    }.contentShape(Rectangle())
                }.buttonStyle(.plain).help("点击选择或拖入视频").accessibilityLabel("导入视频")
            } else {
                HStack(spacing:10) {
                    icon("plus","导入视频"){s.choose()}
                    icon(s.playing ? "pause.fill":"play.fill",s.playing ? "暂停":"播放"){
                        s.playing.toggle()
                        if s.playing {s.player.play()} else {s.player.pause()}
                    }
                    icon(s.visible ? "eye":"eye.slash",s.visible ? "隐藏":"显示"){
                        s.visible.toggle()
                        if s.visible {s.panel.orderFrontRegardless()} else {s.panel.orderOut(nil)}
                    }
                    icon(s.through ? "cursorarrow.rays":"cursorarrow",s.through ? "关闭鼠标穿透":"开启鼠标穿透"){s.through.toggle()}.tint(s.through ? Color.accentColor:nil)
                    icon("folder","查看透明视频"){if let u=s.movie {NSWorkspace.shared.activateFileViewerSelecting([u])}}
                }
                HStack {
                    Image(systemName:"minus.magnifyingglass")
                    Slider(value:$s.size,in:120...680).accessibilityLabel("人物大小")
                    Image(systemName:"plus.magnifyingglass")
                }.padding(.horizontal,6)
            }
            HStack {
                Menu {
                    ForEach(s.clips,id: \.self) { u in
                        Button {s.select(u)} label:{
                            Label(s.title(u),systemImage:s.movie == u ? "checkmark":"film")
                        }
                    }
                } label: {
                    Label(s.movie.map{s.title($0)} ?? "视频库 (\(s.clips.count))",systemImage:"film.stack").lineLimit(1)
                }.disabled(s.clips.isEmpty || s.progress != nil)
                Spacer()
                icon("pencil.tip.crop.circle","修正首帧，跟踪保留或移除区域"){s.correct()}.disabled(s.progress != nil)
                icon("power","退出 DancePet"){NSApp.terminate(nil)}
            }
            if let problem = s.problem { Text(problem).font(.caption).lineLimit(3).help(problem) }
        }
        .padding(.horizontal,18).frame(width:350).padding(.vertical,18).onAppear { if s.progress == nil {s.refresh()} }
        .glassEffect(.regular,in:.rect(cornerRadius:30))

        .dropDestination(for:URL.self) { items,_ in
            guard let url = items.first,s.task == nil else {return false}
            s.load(url);return true
        } isTargeted:{s.hover = $0}
    }
}

private struct GitHubRelease: Decodable {
    struct Asset: Decodable { let name: String }
    let tag_name: String
    let assets: [Asset]

    static let releases = URL(string:"https://github.com/wangdongovo/DancePet/releases")!

    static func latest() async throws -> GitHubRelease {
        let url = URL(string:"https://api.github.com/repos/wangdongovo/DancePet/releases/latest")!
        var request = URLRequest(url:url, cachePolicy:.reloadIgnoringLocalCacheData, timeoutInterval:15)
        request.setValue("DancePet", forHTTPHeaderField:"User-Agent")
        let (data,response) = try await URLSession.shared.data(for:request)
        guard (response as? HTTPURLResponse)?.statusCode == 200 else {
            throw Failure("GitHub 暂时无法提供版本信息，请稍后重试。")
        }
        return try JSONDecoder().decode(Self.self, from:data)
    }

    func update(for current:String) throws -> (version:String, download:URL?)? {
        func components(_ value:String) throws -> [Int] {
            let parts = value.split(separator:".", omittingEmptySubsequences:false)
            let numbers = parts.compactMap { Int($0) }
            guard numbers.count == 3, numbers.allSatisfy({ $0 >= 0 }),
                  numbers.map(String.init).joined(separator:".") == value else {
                throw Failure("无法识别版本号，请查看 GitHub 发布页。")
            }
            return numbers
        }
        let version = tag_name.hasPrefix("v") ? String(tag_name.dropFirst()) : tag_name
        guard try components(current).lexicographicallyPrecedes(components(version)) else {return nil}
        let file = "DancePet-\(version)-arm64.zip"
        let url = Self.releases.appendingPathComponent("download/\(tag_name)/\(file)")
        return (version, assets.contains { $0.name == file } ? url : nil)
    }
}

private final class ControlsPanel: NSPanel {
    override var canBecomeKey: Bool {true}

    override func resignKey() {
        super.resignKey()
        if isVisible {orderOut(nil)}
    }
}
@main
@MainActor final class DancePet: NSObject, NSApplicationDelegate {
    private var statusItem: NSStatusItem?
    private var panel: NSPanel?
    private var checkingUpdate = false
    private lazy var studio = Studio()

    static func main() {
        let app = NSApplication.shared
        let delegate = DancePet()
        app.delegate = delegate
        app.setActivationPolicy(.accessory)
        withExtendedLifetime(delegate) { app.run() }
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        installItem()
        NotificationCenter.default.addObserver(self, selector:#selector(checkItem),
            name:NSApplication.didChangeScreenParametersNotification, object:nil)
        DispatchQueue.main.asyncAfter(deadline:.now()+1) { [weak self] in
            guard let self, self.panel == nil else {return}
            if !self.hasAnchor {self.showPanel()}
        }
    }

    private func installItem() {
        if let old=statusItem {NSStatusBar.system.removeStatusItem(old)}
        let item=NSStatusBar.system.statusItem(withLength:NSStatusItem.squareLength)
        statusItem=item
        item.isVisible=true
        guard let button=item.button else {return}
        let logo=Bundle.main.url(forResource:"DancePetMenu@2x",withExtension:"png")
            .flatMap {NSImage(contentsOf:$0)}
        let icon=logo ?? NSImage(systemSymbolName:"figure.dance",accessibilityDescription:"DancePet")
        icon?.size=NSSize(width:18,height:18)
        icon?.isTemplate=true
        button.image=icon
        if icon == nil {button.title="D"}
        button.toolTip="DancePet"
        button.setAccessibilityLabel("DancePet")
        button.target=self
        button.action = #selector(statusClick(_:))
        button.sendAction(on:[.leftMouseDown,.rightMouseUp])
    }

    @objc private func statusClick(_ button:NSStatusBarButton) {
        let event = NSApp.currentEvent
        guard event?.type == .rightMouseUp || event?.modifierFlags.contains(.control) == true else {
            toggle()
            return
        }
        let menu = NSMenu()
        menu.addItem(withTitle:"关于 DancePet", action:#selector(showAbout), keyEquivalent:"").target = self
        let check = menu.addItem(withTitle:checkingUpdate ? "正在检查更新…" : "检查更新…",
                                 action:checkingUpdate ? nil : #selector(checkForUpdates), keyEquivalent:"")
        check.target = self
        menu.addItem(.separator())
        menu.addItem(withTitle:"退出 DancePet", action:#selector(NSApplication.terminate(_:)), keyEquivalent:"q").target = NSApp
        menu.popUp(positioning:nil, at:NSPoint(x:0,y:button.bounds.minY), in:button)
    }

    @objc private func showAbout() {
        panel?.orderOut(nil)
        let style = NSMutableParagraphStyle()
        style.alignment = .center
        let credits = NSMutableAttributedString(
            string:"将视频中的人物变成桌面上循环播放的动态桌宠。\n视频处理在本机完成。\n\n",
            attributes:[.font:NSFont.systemFont(ofSize:12), .foregroundColor:NSColor.labelColor,
                        .paragraphStyle:style])
        credits.append(NSAttributedString(string:"GitHub 项目主页", attributes:[
            .link:GitHubRelease.releases.deletingLastPathComponent(),
            .font:NSFont.systemFont(ofSize:12), .paragraphStyle:style]))
        NSApp.activate(ignoringOtherApps:true)
        NSApp.orderFrontStandardAboutPanel(options:[
            .applicationName:"DancePet",
            .applicationIcon:NSApp.applicationIconImage as Any,
            .credits:credits,
            NSApplication.AboutPanelOptionKey(rawValue:"Copyright"):"非商业测试版"
        ])
    }

    @objc private func checkForUpdates() {
        guard !checkingUpdate else {return}
        checkingUpdate = true
        Task {
            defer {checkingUpdate = false}
            let alert = NSAlert()
            var destination:URL?
            do {
                guard let current = Bundle.main.object(forInfoDictionaryKey:"CFBundleShortVersionString") as? String
                else {throw Failure("无法读取当前版本。")}
                let release = try await GitHubRelease.latest()
                if let update = try release.update(for:current) {
                    alert.messageText = "发现新版本 DancePet \(update.version)"
                    alert.informativeText = "当前版本为 \(current)。下载并解压后，请退出 DancePet，再用新版替换原应用。"
                    destination = update.download ?? GitHubRelease.releases.appendingPathComponent("latest")
                    alert.addButton(withTitle:update.download == nil ? "查看发布页" : "下载更新")
                    alert.addButton(withTitle:"稍后")
                } else {
                    alert.messageText = "暂无可用更新"
                    alert.informativeText = "当前版本为 DancePet \(current)。"
                    alert.addButton(withTitle:"好")
                }
            } catch {
                alert.messageText = "检查更新失败"
                alert.informativeText = error.localizedDescription
                alert.addButton(withTitle:"查看发布页")
                alert.addButton(withTitle:"取消")
                destination = GitHubRelease.releases
            }
            NSApp.activate(ignoringOtherApps:true)
            if alert.runModal() == .alertFirstButtonReturn, let destination {
                NSWorkspace.shared.open(destination)
            }
        }
    }

    private var hasAnchor:Bool {
        guard let item=statusItem, item.isVisible, let window=item.button?.window,
              let screen=window.screen else {return false}
        return window.isVisible && screen.frame.intersects(window.frame)
    }

    @objc private func checkItem() {
        if statusItem?.button == nil || statusItem?.isVisible != true {installItem()}
    }

    func applicationShouldHandleReopen(_ sender:NSApplication,hasVisibleWindows flag:Bool)->Bool {
        if !hasAnchor {installItem()}
        showPanel()
        return false
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender:NSApplication)->Bool {false}

    private func toggle() {
        if let panel, panel.isVisible, panel.isOnActiveSpace, panel.isKeyWindow {
            panel.orderOut(nil)
        } else {
            showPanel()
        }
    }

    private func showPanel() {
        if panel == nil {
            let host=NSHostingController(rootView:StudioView(s:studio).fixedSize())
            host.sizingOptions=[.intrinsicContentSize,.preferredContentSize]
            // A status item must be able to show its panel while another app is active.
            let window=ControlsPanel(contentRect:NSRect(x:0,y:0,width:350,height:190),styleMask:[.borderless,.nonactivatingPanel],backing:.buffered,defer:false)
            window.isReleasedWhenClosed=false
            window.isOpaque=false
            window.backgroundColor = .clear
            window.level = .popUpMenu
            window.hidesOnDeactivate=false
            window.collectionBehavior=[.moveToActiveSpace,.fullScreenAuxiliary]
            window.contentViewController=host
            panel=window
        }
        guard let panel, let content=panel.contentView else {return}
        if studio.progress == nil {studio.refresh()}
        content.layoutSubtreeIfNeeded()
        panel.setContentSize(content.fittingSize)
        let anchor=hasAnchor ? statusItem?.button?.window : nil
        if let screen=anchor?.screen ?? NSScreen.main {
            let r=screen.visibleFrame
            let x=(anchor?.frame.midX ?? (r.maxX-185))-panel.frame.width/2
            panel.setFrameTopLeftPoint(NSPoint(x:max(r.minX,min(x,r.maxX-panel.frame.width)),y:r.maxY-5))
        }
        panel.orderFrontRegardless()
        panel.makeKey()
    }
}
import zlib

final class MatteWriter {
    let file:FileHandle
    let w:Int, h:Int
    init(_ url:URL,_ width:Int,_ height:Int) throws {
        w=width;h=height
        try [UInt32(w),UInt32(h)].withUnsafeBytes {try Data($0).write(to:url)}
        file=try FileHandle(forWritingTo:url)
        try file.seekToEnd()
    }
    func append(_ frame:CVPixelBuffer,_ time:Double) throws {
        guard CVPixelBufferLockBaseAddress(frame,.readOnly)==0 else {throw Failure("无法保存蒙版")}
        defer {CVPixelBufferUnlockBaseAddress(frame,.readOnly)}
        var a=[UInt8](repeating:0,count:w*h)
        let p=CVPixelBufferGetBaseAddress(frame)!.assumingMemoryBound(to:UInt8.self)
        for y in 0..<h {
            let row=p+y*CVPixelBufferGetBytesPerRow(frame)
            for x in 0..<w {a[y*w+x]=row[4*x+3]}
        }
        var count=compressBound(UInt(a.count))
        var bytes=[UInt8](repeating:0,count:Int(count))
        guard compress2(&bytes,&count,a,UInt(a.count),1)==Z_OK else {throw Failure("无法压缩蒙版")}
        try withUnsafeBytes(of:time){try file.write(contentsOf:Data($0))}
        try withUnsafeBytes(of:UInt32(count)){try file.write(contentsOf:Data($0))}
        try file.write(contentsOf:Data(bytes.prefix(Int(count))))
    }
}

final class MatteStream {
    let data:Data
    let w:Int,h:Int
    var index=[(Double,Int,Int)]()
    private var lastTime = -1.0
    private var prior = [UInt8]()
    // Filter small edge oscillations, reset on seek, loop and fast movement.
    func stabilize(_ field:inout [UInt8], at time:Double) {
        if time>lastTime && time-lastTime<0.09 && prior.count==field.count {
            let weight = Int(256 * exp(-(time-lastTime)/0.04))
            for i in field.indices {
                let value=Int(field[i])
                if value==0 || value==255 {continue}
                let delta=Int(prior[i])-value
                let distance=abs(delta)
                if distance<112 {
                    field[i]=UInt8(value+delta*weight*(112-distance)/28672)
                }
            }
        }
        prior=field
        lastTime=time
    }
    init(_ url:URL) throws {
        let d=try Data(contentsOf:url,options:.mappedIfSafe)
        guard d.count>=20 else {throw Failure("蒙版不完整")}
        data=d
        func size(_ i:Int)->Int { d.withUnsafeBytes{Int($0.loadUnaligned(fromByteOffset:i,as:UInt32.self))} }
        w=size(0);h=size(4)
        guard (1...4096).contains(w),(1...4096).contains(h) else {throw Failure("蒙版尺寸无效")}
        var pos=8
        while pos+12<=d.count {
            let t=d.withUnsafeBytes{$0.loadUnaligned(fromByteOffset:pos,as:Double.self)}
            let n=size(pos+8)
            pos+=12
            guard pos+n<=d.count else {throw Failure("蒙版损坏")}
            index.append((t,pos,n))
            pos+=n
        }
    }
    func read(_ t:Double)->[UInt8]? {
        var l=0,r=index.count
        while l<r {
            let mid=(l+r)/2
            if index[mid].0<t {l=mid+1} else {r=mid}
        }
        if l>0 && (l==index.count || t-index[l-1].0<index[l].0-t) {l-=1}
        let (_,start,len)=index[l]
        var a=[UInt8](repeating:0,count:w*h)
        var n=UInt(w*h)
        let result=data.withUnsafeBytes{uncompress(&a,&n,$0.baseAddress!.advanced(by:start).assumingMemoryBound(to:UInt8.self),UInt(len))}
        return result==Z_OK && n==w*h ? a:nil
    }
}

// Fixed in frame coordinates to avoid breathing when the subject moves.
// Two separable box passes approximate a smooth coverage field. Coverage
// remains clipped to the original support, including existing library clips.
private func coverage(_ mask:[UInt8],_ w:Int,_ h:Int)->[UInt8] {
    let k=UInt32(max(2,min(5,min(w,h)/230))*2+1)
    guard min(w,h)>Int(k) else {return mask}
    var result=[UInt8](repeating:0,count:w*h)
    let temp=UnsafeMutablePointer<UInt8>.allocate(capacity:w*h)
    defer {temp.deallocate()}
    let ok=mask.withUnsafeBytes { source in
        result.withUnsafeMutableBytes { dest in
            var a=vImage_Buffer(data:UnsafeMutableRawPointer(mutating:source.baseAddress!),height:UInt(h),width:UInt(w),rowBytes:w)
            var b=vImage_Buffer(data:temp,height:UInt(h),width:UInt(w),rowBytes:w)
            var c=vImage_Buffer(data:dest.baseAddress,height:UInt(h),width:UInt(w),rowBytes:w)
            let flag=vImage_Flags(kvImageEdgeExtend)
            return vImageBoxConvolve_Planar8(&a,&b,nil,0,0,k,k,0,flag)==0 && vImageBoxConvolve_Planar8(&b,&c,nil,0,0,k,k,0,flag)==0
        }
    }
    return ok ? result:mask
}

private struct Feather {
    let sides:[Int], vertical:[Int]
    init(_ w:Int,_ h:Int) {
        let short=Double(min(w,h))
        func ramp(_ distance:Int,_ width:Double)->Int {
            let t=min(1,max(0,Double(distance-3)/max(1,width)))
            return Int((255*t*t*(3-2*t)).rounded())
        }
        sides=(0..<w).map { ramp(min($0,w-1-$0),short*0.13) }
        vertical=(0..<h).map { y in
            min(ramp(y,short*0.045),ramp(h-1-y,min(Double(h)*0.175,short*0.31)))
        }
    }
}

// Composite decoded video into explicit premultiplied BGRA before presenting.
func transparentFrame(_ b:CVPixelBuffer,_ mask:MatteStream?,_ t:Double)->CGImage? {
    let w=CVPixelBufferGetWidth(b),h=CVPixelBufferGetHeight(b)
    guard CVPixelBufferGetPixelFormatType(b)==kCVPixelFormatType_32BGRA,
          CVPixelBufferLockBaseAddress(b,.readOnly)==0 else {return nil}
    defer {CVPixelBufferUnlockBaseAddress(b,.readOnly)}
    let p=CVPixelBufferGetBaseAddress(b)!.assumingMemoryBound(to:UInt8.self)
    let stride=CVPixelBufferGetBytesPerRow(b)
    let matte = mask?.w==w && mask?.h==h ? mask?.read(t):nil
    let alpha=matte ?? (0..<(w*h)).map {p[($0/w)*stride+($0%w)*4+3]}
    var soft=coverage(alpha,w,h)
    mask?.stabilize(&soft,at:t)
    let fade=Feather(w,h)
    var bytes=Data(count:w*h*4)
    bytes.withUnsafeMutableBytes { raw in
        let d=raw.baseAddress!.assumingMemoryBound(to:UInt8.self)
        for y in 0..<h {
            let row=p+y*stride
            for x in 0..<w {
                let i=y*w+x,k=i*4,j=x*4
                let original=alpha[i]
                if original==0 {continue}
                let density=Int(soft[i])
                if density<=98 {continue}
                var gain=(fade.sides[x]*fade.vertical[y]+127)/255
                if gain==0 {continue}
                if density==255 && original==255 && gain==255 {
                    d[k]=row[j];d[k+1]=row[j+1];d[k+2]=row[j+2];d[k+3]=255
                    continue
                }
                let u=min(255,(density-98)*255/133)
                let edge=u*u*(765-2*u)/65025
                let a=min(Int(original),edge)
                gain=gain*a/255
                if gain==0 {continue}
                var q=row+j
                var blend=0
                if density<244 && x>0 && x+1<w && y>0 && y+1<h {
                    let dx=Int(soft[i+1])-Int(soft[i-1])
                    let dy=Int(soft[i+w])-Int(soft[i-w])
                    let norm=max(1,max(abs(dx),abs(dy)))
                    let radius=max(2,min(6,min(w,h)/180))
                    let xx=max(0,min(w-1,x+radius*dx/norm))
                    let yy=max(0,min(h-1,y+radius*dy/norm))
                    if alpha[yy*w+xx]>245 && Int(soft[yy*w+xx])>density {
                        q=p+yy*stride+xx*4
                        blend=min(224,(244-density)*2)
                    }
                }
                for c in 0..<3 {
                    let base=min(255,Int(row[j+c])*255/Int(original))
                    let rgb=(base*(255-blend)+Int(q[c])*blend+127)/255
                    d[k+c]=UInt8((rgb*gain+127)/255)
                }
                d[k+3]=UInt8(gain)
            }
        }
    }
    let info=CGBitmapInfo.byteOrder32Little.union(CGBitmapInfo(rawValue:CGImageAlphaInfo.premultipliedFirst.rawValue))
    return CGImage(width:w,height:h,bitsPerComponent:8,bitsPerPixel:32,bytesPerRow:w*4,space:CGColorSpaceCreateDeviceRGB(),bitmapInfo:info,provider:CGDataProvider(data:bytes as CFData)!,decode:nil,shouldInterpolate:true,intent:.defaultIntent)
}
